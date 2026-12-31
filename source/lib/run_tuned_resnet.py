from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import optuna
import pandas as pd
import torch
from optuna.pruners import MedianPruner
from optuna.samplers import TPESampler

SRC = Path(__file__).resolve().parent
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import features.parquet_loader as pl  # noqa: E402
import run_experiments as rx  # noqa: E402
from dataset import SignalClipDataset, fit_signal_scaler  # noqa: E402
from models.resnet1d import ResNet1D  # noqa: E402
from paths import CONFIG_DIR, PROJECT_ROOT, REPORTS_DIR, RESULTS_DIR  # noqa: E402


def _results_path(rel, root=PROJECT_ROOT):
    rel = Path(rel)
    root = Path(root)
    if (root.resolve() == PROJECT_ROOT.resolve()
            and rel.parts and rel.parts[0] == 'results'):
        return Path(RESULTS_DIR).joinpath(*rel.parts[1:])
    return root / rel
from samplers import make_class_weighted_sampler  # noqa: E402
from train import _resolve_device  # noqa: E402
from utils import patient_level_probs, save_json, set_seed  # noqa: E402

GRID_FILE = CONFIG_DIR / 'resnet_tuned_grid.json'
SEED = 42
MODEL_TAG = 'resnet_tuned'
MODALITY = 'eeg_ecg'
CONTROL_ATOL = 1e-6
CONTROL_HOLDOUT_REPORT = 'holdout_resnet_eeg_ecg_s42.json'
CONTROL_CV_REPORT = 'cv_resnet_eeg_ecg_s42.json'
N_FOLDS = 10
SMOKE_EPOCHS = 2
SMOKE_TRIALS = 2
SMOKE_PATIENTS_PER_CLASS = 20


class ControlGateError(RuntimeError):
    pass



def load_grid(path=GRID_FILE):
    grid = json.loads(Path(path).read_text(encoding='utf-8'))
    space = grid.get('search_space') or []
    names = [s.get('name') for s in space]
    if names != ['lr', 'dropout', 'weight_decay']:
        raise SystemExit('config %s: search_space must be exactly lr, '
                         'dropout, weight_decay in that order (S3); got %s'
                         % (path, names))
    spec = {s['name']: s for s in space}
    lr, dropout, wd = spec['lr'], spec['dropout'], spec['weight_decay']
    if not (lr.get('type') == 'float' and lr.get('log') is True
            and float(lr.get('low', -1)) == 5e-4
            and float(lr.get('high', -1)) == 3e-3):
        raise SystemExit('config %s: lr must be log-uniform over 5e-4..3e-3 '
                         '(S3); got %s' % (path, lr))
    if not (dropout.get('type') == 'float'
            and float(dropout.get('low', -1)) == 0.1
            and float(dropout.get('high', -1)) == 0.3):
        raise SystemExit('config %s: dropout must be uniform over 0.1..0.3 '
                         '(S3); got %s' % (path, dropout))
    if not (wd.get('type') == 'categorical'
            and {float(c) for c in wd.get('choices') or []}
            == {0.0, 1e-4, 1e-3}):
        raise SystemExit('config %s: weight_decay must be categorical over '
                         '0, 1e-4, 1e-3 (S3); got %s' % (path, wd))
    study = grid.get('study') or {}
    if study.get('sampler') != 'tpe':
        raise SystemExit('config %s: study.sampler must be tpe (S3); got %s'
                         % (path, study.get('sampler')))
    if int(study.get('n_trials', 0)) != 25:
        raise SystemExit('config %s: study.n_trials must be 25 (S4); got %s'
                         % (path, study.get('n_trials')))
    if int(study.get('n_folds', 0)) != N_FOLDS:
        raise SystemExit('config %s: study.n_folds must be %d (S4); got %s'
                         % (path, N_FOLDS, study.get('n_folds')))
    pruner = study.get('pruner') or {}
    if not (pruner.get('type') == 'median'
            and int(pruner.get('n_startup_trials', -1)) == 5
            and int(pruner.get('n_warmup_steps', -1)) == 1):
        raise SystemExit('config %s: pruner must be median with 5 startup '
                         'trials and 1 warmup fold (S4); got %s'
                         % (path, pruner))
    if not (study.get('study_name') and study.get('storage')):
        raise SystemExit('config %s: study.study_name and study.storage are '
                         'required for the durable SQLite study (S13); got '
                         '%s' % (path, study))
    cap = grid.get('capacity') or {}
    for key in ('channels', 'depth', 'kernel', 'batch_size', 'epochs',
                'patience'):
        if key not in cap:
            raise SystemExit('config %s: capacity.%s missing (S2/S3)'
                             % (path, key))
    if (cap['channels'], cap['depth'], cap['kernel']) != (32, 3, 7):
        raise SystemExit('config %s: capacity must stay channels=32 depth=3 '
                         'kernel=7 (published configuration, S3); got %s'
                         % (path, (cap['channels'], cap['depth'], cap['kernel'])))
    if cap['batch_size'] != 32 or cap['epochs'] != 100 or cap['patience'] != 10:
        raise SystemExit('config %s: protocol must stay batch 32 / 100 epochs / '
                         'patience 10 (S2); got %s' % (path, cap))
    if set(grid.get('artifacts') or {}) != {
            'holdout_predictions', 'val_predictions', 'holdout_report',
            'val_report', 'search_log'}:
        raise SystemExit('config %s: artifacts must be exactly the five S6 '
                         'roles; got %s' % (path,
                                            sorted(grid.get('artifacts') or {})))
    return grid


_GRID = load_grid()
N_TRIALS = int(_GRID['study']['n_trials'])
SEARCH_SPACE = _GRID['search_space']
PRUNER_CFG = _GRID['study']['pruner']


def trial_cfg(grid, params, seed, fold_number):
    cfg = dict(grid['capacity'])
    cfg.update(params)
    cfg['sampler_seed'] = int(seed) + 1000 * int(fold_number)
    return cfg


def suggest_params(trial, space=None):
    space = SEARCH_SPACE if space is None else space
    params = {}
    for spec in space:
        name = spec['name']
        if spec['type'] == 'categorical':
            params[name] = trial.suggest_categorical(name, spec['choices'])
        else:
            params[name] = trial.suggest_float(name, spec['low'], spec['high'],
                                               log=bool(spec.get('log')))
    return params


def build_pruner(grid=None):
    cfg = (grid or _GRID)['study']['pruner']
    return MedianPruner(n_startup_trials=int(cfg['n_startup_trials']),
                        n_warmup_steps=int(cfg['n_warmup_steps']))



def study_db_path(grid=None, seed=SEED, root=PROJECT_ROOT):
    rel = (grid or _GRID)['study']['storage'].format(seed=seed)
    return _results_path(rel, root)


def study_label(db_path=None, study=None):
    if db_path is None and study is not None:
        storage = getattr(study._storage, '_backend', study._storage)
        url = str(getattr(storage, 'url', '') or '')
        if url.startswith('sqlite:///'):
            db_path = url[len('sqlite:///'):]
    if db_path is None:
        return None
    path = Path(db_path)
    if path.is_relative_to(PROJECT_ROOT):
        return str(path.relative_to(PROJECT_ROOT))
    return str(path)


def open_study(args, grid=None, db_path=None, resume=False):
    grid = grid or _GRID
    name = grid['study']['study_name']
    sampler = TPESampler(seed=int(args.seed))
    if db_path is None:
        return optuna.create_study(study_name=name, direction='maximize',
                                   sampler=sampler, pruner=build_pruner(grid))
    db_path = Path(db_path)
    storage = 'sqlite:///%s' % db_path
    if resume:
        if not db_path.exists():
            raise SystemExit(
                '--resume (S13): no existing study at %s — refusing to '
                'create a fresh one; run without --resume to start the study'
                % study_label(db_path))
        try:
            return optuna.load_study(study_name=name, storage=storage,
                                     sampler=sampler,
                                     pruner=build_pruner(grid))
        except KeyError:
            raise SystemExit(
                '--resume (S13): %s holds no study named %r — refusing to '
                'create a fresh one' % (study_label(db_path), name))
    db_path.parent.mkdir(parents=True, exist_ok=True)
    return optuna.create_study(study_name=name, storage=storage,
                               direction='maximize', sampler=sampler,
                               pruner=build_pruner(grid), load_if_exists=True)


def remaining_trials(study, budget=None):
    return max(0, int(N_TRIALS if budget is None else budget) - len(study.trials))


def trial_log(study, grid=None, seed=SEED, status='running', db_path=None):
    grid = grid or _GRID
    completed = [t for t in study.trials
                 if t.state == optuna.trial.TrialState.COMPLETE]
    pruned = [t for t in study.trials
              if t.state == optuna.trial.TrialState.PRUNED]
    best = study.best_trial if completed else None
    return {
        'tool': 'run_tuned_resnet',
        'model': MODEL_TAG,
        'modality': MODALITY,
        'seed': int(seed),
        'status': status,
        'capacity': dict(grid['capacity']),
        'study': {'name': study.study_name, 'sampler': 'tpe',
                  'sampler_seed': int(seed),
                  'direction': 'maximize',
                  'storage': study_label(db_path, study),
                  'n_trials': int(len(study.trials)),
                  'budget': int(N_TRIALS),
                  'pruner': dict(grid['study']['pruner'])},
        'n_trials': int(len(study.trials)),
        'n_completed': len(completed),
        'n_pruned': len(pruned),
        'n_folds': N_FOLDS,
        'objective': 'mean patient-level validation AUC across the ten '
                     'development folds (S4)',
        'search_space': grid['search_space'],
        'trials': [
            {'number': t.number, 'state': t.state.name,
             'params': dict(t.params),
             'value': (None if t.value is None else float(t.value)),
             'fold_numbers': [int(k)
                              for k in t.user_attrs.get('fold_numbers', [])],
             'fold_aucs': [float(a)
                           for a in t.user_attrs.get('fold_aucs', [])],
             'std_auc': t.user_attrs.get('std_auc'),
             'duration_seconds': (round(t.duration.total_seconds(), 1)
                                  if t.duration else None)}
            for t in study.trials],
        'best_trial_number': None if best is None else int(best.number),
        'best_params': None if best is None else dict(best.params),
        'selection_rule': 'max mean patient-level validation AUC across '
                          'the ten development folds (study.best_trial, S4)',
        'mean_auc': None if best is None else float(best.value),
        'std_auc': (None if best is None
                    else float(best.user_attrs['std_auc'])),
        'running_best': (None if best is None else
                         {'trial_number': int(best.number),
                          'mean_auc': float(best.value),
                          'std_auc': float(best.user_attrs['std_auc']),
                          'params': dict(best.params)}),
    }


def write_json_atomic(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    save_json(tmp, payload)
    os.replace(tmp, path)


def relief(device=None):
    gc.collect()
    if getattr(device, 'type', None) == 'cuda':
        torch.cuda.empty_cache()


def make_objective(plan, nfm, full_ds, args, grid, store, max_epochs=None,
                   log=print):
    folds = sorted(plan.folds, key=lambda f: int(f.number))

    def objective(trial):
        params = suggest_params(trial, grid['search_space'])
        aucs, parts, fold_ids, best_epochs = [], [], [], []
        for step, fold in enumerate(folds):
            cfg = trial_cfg(grid, params, args.seed, fold.number)
            run = fit_fold(plan, nfm, full_ds, args, fold.number, cfg,
                           max_epochs=max_epochs)
            aucs.append(float(run['fitted']['best_auc']))
            best_epochs.append(int(run['fitted']['best_epoch']))
            running = float(np.mean(aucs))
            trial.report(running, step=step)
            log('trial %3d | fold %2d/%d | running mean val AUC %.4f | %s'
                % (trial.number, step + 1, len(folds), running, params))
            if trial.should_prune():
                trial.set_user_attr('fold_aucs', list(aucs))
                trial.set_user_attr('fold_best_epochs', list(best_epochs))
                trial.set_user_attr('fold_numbers',
                                    [int(f.number) for f in folds[:step + 1]])
                release(run, args.device)
                raise optuna.TrialPruned()
            parts.append(val_predictions(run))
            fold_ids.append(int(fold.number))
            release(run, args.device)
        trial.set_user_attr('fold_numbers', fold_ids)
        trial.set_user_attr('fold_aucs', aucs)
        trial.set_user_attr('fold_best_epochs', best_epochs)
        trial.set_user_attr('std_auc', float(np.std(aucs)))
        store[trial.number] = {'params': dict(params), 'parts': parts,
                               'fold_ids': fold_ids}
        return running

    return objective


def run_study(plan, nfm, full_ds, args, grid, max_epochs=None, n_trials=None,
              log=print, study=None, log_path=None, budget=None):
    budget = int(N_TRIALS if budget is None else budget)
    if study is None:
        study = open_study(args, grid)
    chunk = remaining_trials(study, budget)
    if n_trials is not None:
        chunk = min(int(n_trials), chunk)
    store = {}

    def _timing(study_, trial):
        seconds = trial.duration.total_seconds() if trial.duration else 0.0
        if trial.state != optuna.trial.TrialState.COMPLETE:
            log('trial %3d | %s | %6.1fs | %s'
                % (trial.number, trial.state, seconds, dict(trial.params)))
        else:
            log('trial %3d | mean val AUC %.4f | %6.1fs | %s'
                % (trial.number, trial.value, seconds, dict(trial.params)))
        if log_path is not None:
            write_json_atomic(log_path, trial_log(study_, grid, args.seed,
                                                 status='running'))
        relief(args.device)

    if chunk <= 0:
        log('budget %d already spent: %d trial(s) stored, running none '
            '(S13)' % (budget, len(study.trials)))
    else:
        log('this chunk runs at most %d trial(s) | %d of %d already stored'
            % (chunk, len(study.trials), budget))
        study.optimize(make_objective(plan, nfm, full_ds, args, grid, store,
                                      max_epochs=max_epochs, log=log),
                       n_trials=chunk, callbacks=[_timing],
                       show_progress_bar=False)
    if log_path is not None:
        write_json_atomic(log_path, trial_log(study, grid, args.seed,
                                             status='running'))
    completed = [t for t in study.trials
                 if t.state == optuna.trial.TrialState.COMPLETE]
    if not completed:
        raise ValueError('tuned ResNet study %r holds no completed trial after '
                         '%d attempt(s)'
                         % (study.study_name, len(study.trials)))
    pruned = [t for t in study.trials
              if t.state == optuna.trial.TrialState.PRUNED]
    log('study %s | %d trials | %d completed | %d pruned by the median '
        'pruner (startup %d trials, warmup %d fold(s))'
        % (study.study_name, len(study.trials), len(completed), len(pruned),
           int(grid['study']['pruner']['n_startup_trials']),
           int(grid['study']['pruner']['n_warmup_steps'])))
    return study, store


def best_parts(study, store):
    best = study.best_trial
    if best.number not in store:
        raise SystemExit('best trial %d holds no stored validation '
                         'predictions' % best.number)
    return store[best.number]



def artifact_paths(grid=None, seed=SEED, root=PROJECT_ROOT):
    grid = grid or _GRID
    return {role: _results_path(rel.format(seed=seed), root)
            for role, rel in grid['artifacts'].items()}


def second_entry_point_path(grid=None, seed=SEED, root=PROJECT_ROOT):
    grid = grid or _GRID
    return _results_path(grid['second_entry_point'].format(seed=seed), root)


def preflight(paths, skip=()):
    entries = paths.values() if isinstance(paths, dict) else paths
    skip = {Path(p) for p in skip}
    taken = [p for p in entries if Path(p).exists() and Path(p) not in skip]
    if taken:
        raise SystemExit(
            'pre-flight collision check FAILED: %d target artifact(s) already '
            'exist; refusing to overwrite a path another arm may own:\n  %s'
            % (len(taken), '\n  '.join(str(p) for p in taken)))
    return True


def writer_paths(seed=SEED):
    return {
        'val_predictions': rx._shard_npz_path(rx.PREDICTIONS_DIR, 'val',
                                              MODEL_TAG, MODALITY, seed, None),
        'holdout_predictions': rx._shard_npz_path(rx.PREDICTIONS_DIR, 'holdout',
                                                  MODEL_TAG, MODALITY, seed,
                                                  None),
        'holdout_report': rx.REPORTS_DIR / ('holdout_%s_%s_s%d.json'
                                            % (MODEL_TAG, MODALITY, seed)),
        'val_report': rx.REPORTS_DIR / ('val_%s_%s_s%d.json'
                                        % (MODEL_TAG, MODALITY, seed)),
    }



def published_control(reports_dir=REPORTS_DIR):
    reports_dir = Path(reports_dir)
    holdout = json.loads((reports_dir / CONTROL_HOLDOUT_REPORT).read_text(
        encoding='utf-8'))
    cv = json.loads((reports_dir / CONTROL_CV_REPORT).read_text(
        encoding='utf-8'))
    return {'holdout_auc': float(holdout['auc']),
            'fold_aucs': {int(k): float(v['auc'])
                          for k, v in cv['folds'].items()}}


def control_gate(reproduced, published, atol=CONTROL_ATOL):
    mismatches = []
    r_hold = float(reproduced['holdout_auc'])
    p_hold = float(published['holdout_auc'])
    if not abs(r_hold - p_hold) <= atol:
        mismatches.append('holdout AUC: reproduced %.12f vs published %.12f '
                          '(|delta|=%.3g > atol %g)'
                          % (r_hold, p_hold, abs(r_hold - p_hold), atol))
    r_folds = {int(k): float(v) for k, v in reproduced['fold_aucs'].items()}
    p_folds = {int(k): float(v) for k, v in published['fold_aucs'].items()}
    for k in sorted(p_folds):
        if k not in r_folds:
            mismatches.append('fold %d AUC: missing from the reproduction '
                              '(published %.12f)' % (k, p_folds[k]))
        elif not abs(r_folds[k] - p_folds[k]) <= atol:
            mismatches.append('fold %d AUC: reproduced %.12f vs published '
                              '%.12f (|delta|=%.3g > atol %g)'
                              % (k, r_folds[k], p_folds[k],
                                 abs(r_folds[k] - p_folds[k]), atol))
    extra = sorted(set(r_folds) - set(p_folds))
    if extra:
        mismatches.append('unexpected reproduced folds: %s (published report '
                          'has %s)' % (extra, sorted(p_folds)))
    if mismatches:
        raise ControlGateError(
            'control gate FAILED (S5) — no tuned number may be produced, no '
            'tuned artifact will be written:\n  - '
            + '\n  - '.join(mismatches))
    return True


def produce(reproduced, published, writer):
    control_gate(reproduced, published)
    return writer()



def fit_fold(plan, nfm, full_ds, args, fold_number, cfg, max_epochs=None):
    fold = rx._fold_by_number(plan, int(fold_number))
    return fit_fold_split(plan, fold, nfm, full_ds, args, cfg,
                          max_epochs=max_epochs)


def fit_fold_split(plan, fold, nfm, full_ds, args, cfg, max_epochs=None):
    tr = plan.clips_for(fold.train, nfm)
    va = plan.clips_for(fold.val, nfm)
    train_rows, train_labels = rx._resnet_clip_rows(nfm, tr)
    val_rows, val_labels = rx._resnet_clip_rows(nfm, va)

    scaler = fit_signal_scaler(rx._subset_provider(full_ds, tr),
                               modality=MODALITY,
                               mask_concat=args.mask_concat)
    train_ds = SignalClipDataset(train_rows, train_labels, modality=MODALITY,
                                 mask_concat=args.mask_concat, scaler=scaler)
    val_ds = SignalClipDataset(val_rows, val_labels, modality=MODALITY,
                               mask_concat=args.mask_concat, scaler=scaler)
    sampler = make_class_weighted_sampler(train_labels,
                                          seed=int(cfg['sampler_seed']))
    train_loader = rx.make_host_xy_loader(train_ds, sampler, cfg['batch_size'],
                                          args.device)
    val_loader = rx.make_host_xy_loader(val_ds, None, cfg['batch_size'],
                                        args.device)
    model = ResNet1D(in_channels=rx._resnet_in_channels(MODALITY,
                                                        args.mask_concat),
                     channels=cfg['channels'], depth=cfg['depth'],
                     dropout=cfg['dropout'])
    fitted = rx._fit_resnet(model, train_loader, val_loader, val_ds, cfg,
                            args.device, max_epochs=max_epochs)
    return {'fitted': fitted, 'val_loader': val_loader, 'val_ds': val_ds,
            'val_rows': val_rows, 'val_labels': val_labels,
            'n_train': int(len(tr)), 'n_val': int(len(va)),
            'device': args.device}


def val_predictions(run):
    _, clip_probs = rx._evaluate_resnet(run['fitted']['model'],
                                        run['val_loader'], run['val_ds'],
                                        run['device'])
    df = pd.DataFrame({'patient_id': [p for p, _ in run['val_rows']],
                       'outcome': run['val_labels']})
    return patient_level_probs(df, clip_probs)


def release(run, device=None):
    device = device or run['device']
    run.clear()
    if getattr(device, 'type', None) == 'cuda':
        torch.cuda.empty_cache()


def refit_and_score_holdout(plan, nfm, full_ds, args, cfg, max_epochs=None):
    pool_idx = plan.clips_for(plan.cv_pool_patients, nfm)
    test_idx = plan.clips_for(plan.test_patients, nfm)
    pool_rows, pool_labels = rx._resnet_clip_rows(nfm, pool_idx)
    test_rows, test_labels = rx._resnet_clip_rows(nfm, test_idx)
    scaler = fit_signal_scaler(rx._subset_provider(full_ds, pool_idx),
                               modality=MODALITY,
                               mask_concat=args.mask_concat)
    pool_ds = SignalClipDataset(pool_rows, pool_labels, modality=MODALITY,
                                mask_concat=args.mask_concat, scaler=scaler)
    sampler = make_class_weighted_sampler(pool_labels,
                                          seed=int(cfg['sampler_seed']))
    pool_loader = rx.make_host_xy_loader(pool_ds, sampler, cfg['batch_size'],
                                         args.device)
    model = ResNet1D(in_channels=rx._resnet_in_channels(MODALITY,
                                                        args.mask_concat),
                     channels=cfg['channels'], depth=cfg['depth'],
                     dropout=cfg['dropout'])
    fitted = rx._fit_resnet(model, pool_loader, None, None, cfg, args.device,
                            max_epochs=max_epochs)
    test_ds = SignalClipDataset(test_rows, test_labels, modality=MODALITY,
                                mask_concat=args.mask_concat, scaler=scaler)
    test_loader = rx.make_host_xy_loader(test_ds, None, cfg['batch_size'],
                                         args.device)
    metrics, clip_probs = rx._evaluate_resnet(model, test_loader, test_ds,
                                              args.device)
    df = pd.DataFrame({'patient_id': [p for p, _ in test_rows],
                       'outcome': test_labels})
    pids, labels, probs = patient_level_probs(df, clip_probs)
    return {'metrics': metrics, 'pids': pids, 'labels': labels,
            'probs': probs, 'n_pool_train': int(len(pool_idx))}



def run_control(plan, nfm, full_ds, args, seed):
    fold_aucs = {}
    for fold in sorted(plan.folds, key=lambda f: int(f.number)):
        cfg = rx._resnet_cfg(args, fold.number)
        run = fit_fold(plan, nfm, full_ds, args, fold.number, cfg)
        fold_aucs[int(fold.number)] = float(run['fitted']['best_auc'])
        print('control fold %2d | untuned val AUC %.6f'
              % (fold.number, fold_aucs[int(fold.number)]), flush=True)
        release(run, args.device)
    hold = refit_and_score_holdout(plan, nfm, full_ds, args,
                                   rx._resnet_cfg(args, 0))
    print('control holdout | untuned AUC %.6f' % hold['metrics']['auc'],
          flush=True)
    return {'holdout_auc': float(hold['metrics']['auc']), 'fold_aucs': fold_aucs}






def describe(grid, plan, targets, second, seed=SEED, db_path=None):
    cap = grid['capacity']
    study_cfg = grid['study']
    pruner = study_cfg['pruner']
    db_path = study_db_path(grid, seed) if db_path is None else db_path
    spec = {s['name']: s for s in grid['search_space']}
    lr, dropout, wd = spec['lr'], spec['dropout'], spec['weight_decay']
    lines = [
        'tuned 1-D ResNet (row 26) — DRY RUN: no training, no file written',
        'seed %d | modality %s | input = union early+late signal windows '
        '(60 clips/patient, as published) | device handled by --device '
        '(auto keeps the existing auto-detection)' % (seed, MODALITY),
        'plan: %d folds over %d development patients + %d-patient holdout '
        '(10-fold plan builder, S2)'
        % (len(plan.folds), len(plan.cv_pool_patients),
           len(plan.test_patients)),
    ]
    for fold in plan.folds:
        lines.append('  fold %2d: train %3d patients / val %3d patients'
                     % (fold.number, len(fold.train), len(fold.val)))
    lines += [
        'study (S3/S4): ONE Optuna study, sampler=%s seeded %d, direction=%s, '
        '%d trials over %d folds, objective = %s'
        % (study_cfg['sampler'], seed, study_cfg['direction'],
           study_cfg['n_trials'], study_cfg['n_folds'],
           study_cfg['objective']),
        'search space (S3) — capacity is NEVER sampled:',
        '  lr           log-uniform   %g .. %g'
        % (float(lr['low']), float(lr['high'])),
        '  dropout      uniform       %g .. %g'
        % (float(dropout['low']), float(dropout['high'])),
        '  weight_decay categorical   %s'
        % ', '.join('%g' % float(c) for c in wd['choices']),
        'capacity fixed (S3): channels=%s depth=%s kernel=%s batch=%s '
        'epochs=%s patience=%s (never searched)'
        % (cap['channels'], cap['depth'], cap['kernel'], cap['batch_size'],
           cap['epochs'], cap['patience']),
        'pruner (S4): %s, %d startup trials, warmup %d fold(s) -> pruning '
        'permitted from the second fold'
        % (pruner['type'], pruner['n_startup_trials'],
           pruner['n_warmup_steps']),
        'control gate (S5): untuned configuration must reproduce the '
        'published holdout AUC and per-fold AUCs before any tuned number is '
        'produced',
        'study storage (S13): SQLite %s, study_name %r, load_if_exists=True '
        '-> a restarted process resumes the same study, its completed trials '
        'and its TPE posterior, at the next trial number'
        % (study_label(db_path), study_cfg['study_name']),
        'incremental log (S13): %s rewritten atomically after every finished '
        'trial (state, parameters, value, running best), so a kill loses at '
        'most the trial in flight'
        % (targets['search_log'].relative_to(PROJECT_ROOT)
           if targets['search_log'].is_relative_to(PROJECT_ROOT)
           else targets['search_log']),
        'chunked execution (S13): --n-trials N runs at most N further trials '
        'this process (default: the remainder of the %d-trial budget); '
        '--resume continues an existing study and refuses to create one; the '
        'budget is global, so chunks never exceed %d trials in total'
        % (study_cfg['n_trials'], study_cfg['n_trials']),
        'between trials (S13): the fold tensors of the finished trial are '
        'dropped and the allocator caches released before the next trial '
        'starts',
        'artifacts — exactly these %d, written only by a successful run '
        '(S6):' % len(targets),
    ]
    for role, path in targets.items():
        rel = path.relative_to(PROJECT_ROOT) if path.is_relative_to(
            PROJECT_ROOT) else path
        lines.append('  %-20s %s [%s]' % (role, rel,
                                          'EXISTS (preflight would abort)'
                                          if path.exists() else 'free'))
    lines.append('second entry point (S11): %s [%s]'
                 % (second.relative_to(PROJECT_ROOT)
                    if second.is_relative_to(PROJECT_ROOT) else second,
                    'EXISTS' if second.exists() else 'free'))
    lines.append('the search writes no __shard-* file, no per-trial '
                 'prediction file and no per-fold history file')
    return '\n'.join(lines)



def _build_plan_and_data(args, md):
    if args.smoke:
        half = SMOKE_PATIENTS_PER_CLASS
        good = md[md['outcome_label'] == 0].iloc[:half]
        poor = md[md['outcome_label'] == 1].iloc[:half]
        plan = rx.build_plan(pd.concat([good, poor]), n_splits=3)
    else:
        plan = rx.build_plan(md, n_splits=N_FOLDS)
    sub = pl.load_features(strict=not args.smoke,
                           reference_patients=plan.cv_pool_patients)
    sub = sub[sub['Patient_ID'].isin(rx.plan_patients(plan))]
    nfm = rx._build_nfm(sub, MODALITY, args)
    rows_all, labels_all = rx._resnet_clip_rows(nfm,
                                                np.arange(nfm.n_clips))
    full_ds = SignalClipDataset(rows_all, labels_all, modality=MODALITY,
                                mask_concat=args.mask_concat)
    return plan, nfm, full_ds


def _write_artifacts(seed, targets, payload, results, parts, fold_ids, hold,
                     best_params, confirm_mean):
    selection = {'rule': 'Optuna TPE study: best trial by mean validation '
                         'AUC across the ten folds (S4)',
                 'best_params': best_params,
                 'n_trials': int(payload['n_trials']),
                 'mean_auc': confirm_mean,
                 'std_auc': payload.get('std_auc')}
    val_report = rx._cv_report_payload(MODEL_TAG, MODALITY, seed, results,
                                       selection=selection)
    rx._save_val_preds(MODEL_TAG, MODALITY, seed, parts, shard_args=None,
                       folds=fold_ids)
    rx._save_holdout(MODEL_TAG, MODALITY, seed, hold['pids'], hold['labels'],
                     hold['probs'], hold['metrics'],
                     {'n_pool_train': hold['n_pool_train'],
                      'best_params': best_params,
                      'selection': 'Optuna TPE study (S4): best trial by mean '
                                  'validation AUC across the ten folds',
                      'confirm_mean_auc': confirm_mean},
                     shard_args=None)
    save_json(targets['val_report'], val_report)
    save_json(targets['search_log'], payload)


def main(argv=None):
    ap = argparse.ArgumentParser(
        description='From-scratch tuned 1-D ResNet arm '
                    '(pre-registration S1-S8, S13)')
    ap.add_argument('--device', default='auto', choices=('auto', 'cpu', 'cuda'),
                    help='auto keeps the existing auto-detection (S7)')
    ap.add_argument('--seed', type=int, default=SEED)
    ap.add_argument('--mask-concat', action='store_true',
                    help='concatenate the missing mask as extra channels '
                         '(the published arm ran WITHOUT it)')
    ap.add_argument('--dry-run', action='store_true',
                    help='print the fold plan, the Optuna search space, the '
                         'trial budget, the pruner, the study storage and '
                         'every artifact path, then exit without training or '
                         'writing (S8)')
    ap.add_argument('--smoke', action='store_true',
                    help='a few epochs on a tiny subset; writes only under '
                         '/tmp (S8)')
    ap.add_argument('--n-trials', type=int, default=None, metavar='N',
                    help='run at most N further trials in this process, '
                         'continuing the stored study; default: the rest of '
                         'the %d-trial budget, which is global across '
                         'processes (S13)' % N_TRIALS)
    ap.add_argument('--resume', action='store_true',
                    help='continue the existing SQLite study; refuse to '
                         'create one when it is missing (S13)')
    args = ap.parse_args(argv)
    args.late_window = True
    args.delta_features = False

    grid = load_grid()
    targets = artifact_paths(grid, args.seed)
    second = second_entry_point_path(grid, args.seed)
    db_path = study_db_path(grid, args.seed)

    if args.dry_run:
        md = rx.load_patient_outcomes()
        plan = rx.build_plan(md, n_splits=N_FOLDS)
        print(describe(grid, plan, targets, second, args.seed, db_path))
        return 0

    if args.smoke:
        scratch = Path(tempfile.mkdtemp(prefix='resnet_tuned_smoke_',
                                       dir='/tmp'))
        rx.PREDICTIONS_DIR = scratch / 'predictions'
        rx.REPORTS_DIR = scratch / 'reports'
        targets = {role: scratch / path.name for role, path in targets.items()}
        second = scratch / second.name
        db_path = scratch / 'hpo' / db_path.name
        print('smoke: writing only under %s' % scratch, flush=True)

    preflight(targets, skip=[targets['search_log']])

    study = (open_study(args, grid, db_path=db_path, resume=True)
             if args.resume else None)

    args.device = _resolve_device(None if args.device == 'auto' else args.device)
    set_seed(args.seed)
    print('device: %s | seed %d | %d Optuna trials over %d folds | pruner %s '
          '(startup %d, warmup %d)'
          % (args.device, args.seed, N_TRIALS, N_FOLDS, PRUNER_CFG['type'],
             PRUNER_CFG['n_startup_trials'], PRUNER_CFG['n_warmup_steps']),
          flush=True)

    md = rx.load_patient_outcomes()
    plan, nfm, full_ds = _build_plan_and_data(args, md)
    published = None if args.smoke else published_control()
    started = time.perf_counter()

    if args.smoke:
        max_epochs = SMOKE_EPOCHS
        n_trials = SMOKE_TRIALS
        budget = SMOKE_TRIALS
        control = None
        print('smoke: control gate skipped (mini-plan, %d epochs, %d trials, '
              '/tmp only)' % (SMOKE_EPOCHS, SMOKE_TRIALS), flush=True)
    else:
        max_epochs = None
        n_trials = args.n_trials
        budget = N_TRIALS
        control = run_control(plan, nfm, full_ds, args, args.seed)

    def _search_and_write():
        study_ = study if study is not None else open_study(args, grid,
                                                            db_path=db_path)
        study_, store = run_study(plan, nfm, full_ds, args, grid,
                                  max_epochs=max_epochs, n_trials=n_trials,
                                  study=study_, budget=budget,
                                  log_path=targets['search_log'])
        if len(study_.trials) < budget:
            print('chunk complete: %d of %d trials stored in %s | %s | '
                  'continue with --resume --n-trials N'
                  % (len(study_.trials), budget, study_label(db_path),
                     targets['search_log']), flush=True)
            return None
        best = study_.best_trial
        winner = best_parts(study_, store)
        parts, fold_ids = winner['parts'], winner['fold_ids']
        fold_aucs = [float(a) for a in best.user_attrs['fold_aucs']]
        best_epochs = [int(e) for e in best.user_attrs['fold_best_epochs']]
        results = [{'k': int(k), 'auc': float(a), 'best_epoch': int(e)}
                   for k, a, e in zip(fold_ids, fold_aucs, best_epochs)]
        completed = [t for t in study_.trials
                     if t.state == optuna.trial.TrialState.COMPLETE]
        pruned = [t for t in study_.trials
                  if t.state == optuna.trial.TrialState.PRUNED]
        print('best trial %d: %s | mean val AUC %.4f (%d completed, %d '
              'pruned)' % (best.number, dict(best.params), best.value,
                           len(completed), len(pruned)), flush=True)
        hold = refit_and_score_holdout(plan, nfm, full_ds, args,
                                       trial_cfg(grid, dict(best.params),
                                                 args.seed, 0))
        payload = trial_log(study_, grid, args.seed, status='complete',
                            db_path=db_path)
        payload.update({
            'control': (None if control is None else {
                'holdout_auc': control['holdout_auc'],
                'fold_aucs': {str(k): v for k, v in
                              sorted(control['fold_aucs'].items())},
                'published': published}),
            'fold_aucs': {str(k): float(a)
                          for k, a in zip(fold_ids, fold_aucs)},
            'winner_best_epochs': {str(k): int(e)
                                   for k, e in zip(fold_ids, best_epochs)},
            'holdout_auc': float(hold['metrics']['auc']),
            'n_pool_train': hold['n_pool_train'],
            'elapsed_seconds': round(time.perf_counter() - started, 1),
        })
        _write_artifacts(args.seed, targets, payload, results, parts, fold_ids,
                         hold, dict(best.params), float(best.value))
        return payload

    if control is None:
        payload = _search_and_write()
    else:
        payload = produce(control, published, _search_and_write)
    if payload is None:
        return 0
    print('best trial %d: %s | mean val AUC %.4f | holdout AUC %.4f'
          % (payload['best_trial_number'], payload['best_params'],
             payload['mean_auc'], payload['holdout_auc']), flush=True)
    for role, path in targets.items():
        print('written %-20s %s' % (role, path), flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
