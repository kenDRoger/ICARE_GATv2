import argparse
import dataclasses
import hashlib
import itertools
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from cv import build_plan, load_patient_outcomes
from features.node_features import (MODALITIES, build_node_features,
                                    build_training_nfm)
from graph.fold_graphs import (
    DEFAULT_TOPOLOGY,
    _pids_tag,
    build_fold_graphs,
    graph_for,
    plan_patients,
    precompute_plan_te,
)
from models.gat import GATv2Model
from paths import GRID_SPACE_FILE, HPO_DIR, ensure_dirs
from train import build_gat_data_list, fit
from utils import save_json, set_seed

log = logging.getLogger('icare_model.hpo')

SEED = 42
TRIALS_DEFAULT = 50
CV_TRIALS_DEFAULT = 50
CV_FOLDS_DEFAULT = 10
MODEL_IN_CHANNELS = 8

SEARCHES = ('grid', 'optuna')
DEFAULT_SEARCH = 'grid'
GRID_JSON_DEFAULT = GRID_SPACE_FILE

TRAIN_FIXED = {
    'patience': 10,
}

SEARCH_PARAMS = (
    'batch_size', 'max_epochs', 'lr', 'hidden', 'n_layers', 'n_heads',
    'dropout', 'weight_decay', 'artificial_mask_prob',
)

_GRID_BOUNDS = {
    'batch_size': ('choice', (16, 32, 64, 128)),
    'max_epochs': ('range', 50, 200),
    'lr': ('range', 1e-4, 1e-2),
    'hidden': ('choice', (32, 64, 128)),
    'n_layers': ('choice', (1, 2, 3)),
    'n_heads': ('choice', (2, 4, 8, 16)),
    'dropout': ('range', 0.1, 0.3),
    'weight_decay': ('range', 1e-5, 1e-3),
    'artificial_mask_prob': ('choice', (0.0, 0.1, 0.2)),
}
_GRID_TOL = 1e-9


def config_from_params(params):
    model_kwargs = {
        'in_channels': MODEL_IN_CHANNELS,
        'hidden': params['hidden'],
        'n_layers': params['n_layers'],
        'n_heads': params['n_heads'],
        'dropout': params['dropout'],
        'edge_feature': bool(params.get('edge_feature', False)),
    }
    train_config = {
        'batch_size': params['batch_size'],
        'max_epochs': params['max_epochs'],
        'lr': params['lr'],
        'weight_decay': params['weight_decay'],
        'artificial_mask_prob': params['artificial_mask_prob'],
        **TRAIN_FIXED,
    }
    if params.get('pos_weight') not in (None, 1):
        train_config['pos_weight'] = params['pos_weight']
    return model_kwargs, train_config


def build_trial_config(trial, topology_hpo=False, pos_weight_hpo=False):
    params = {
        'hidden': trial.suggest_categorical('hidden', [32, 64, 128]),
        'n_layers': trial.suggest_categorical('n_layers', [1, 2, 3]),
        'n_heads': trial.suggest_categorical('n_heads', [2, 4, 8, 16]),
        'dropout': trial.suggest_float('dropout', 0.1, 0.3),
        'batch_size': trial.suggest_categorical('batch_size', [16, 32, 64, 128]),
        'max_epochs': trial.suggest_int('max_epochs', 50, 200),
        'lr': trial.suggest_float('lr', 1e-4, 1e-2, log=True),
        'weight_decay': trial.suggest_float('weight_decay', 1e-5, 1e-3, log=True),
        'artificial_mask_prob': trial.suggest_float(
            'artificial_mask_prob', 0.0, 0.2, step=0.1),
    }
    if pos_weight_hpo:
        params['pos_weight'] = trial.suggest_categorical(
            'pos_weight', [1, 2, 3])
    if topology_hpo:
        params['topo_mode'] = trial.suggest_categorical('topo_mode', ['topk'])
        params['topo_k'] = trial.suggest_categorical('topo_k', [3, 5, 8, 10, 15])
        params['topo_directed'] = trial.suggest_categorical(
            'topo_directed', [True, False])
    return config_from_params(params)


def load_grid_space(path=None):
    path = Path(path) if path else GRID_JSON_DEFAULT
    with open(path, encoding='utf-8') as fh:
        space = json.load(fh)
    if not isinstance(space, dict):
        raise ValueError('grid space must be a JSON object keyed by dimension')
    for dim in SEARCH_PARAMS:
        if dim not in space:
            raise ValueError('grid space missing dimension %r' % dim)
    for key in space:
        if key not in SEARCH_PARAMS:
            raise ValueError('grid space has unknown dimension %r' % key)
    for dim in SEARCH_PARAMS:
        values = space[dim]
        if not isinstance(values, list) or not values:
            raise ValueError(
                'grid space dimension %r must be a non-empty list' % dim)
        kind = _GRID_BOUNDS[dim][0]
        for v in values:
            if isinstance(v, bool) or not isinstance(v, (int, float)):
                raise ValueError(
                    'grid space dimension %r has non-numeric value %r' % (dim, v))
            if kind == 'choice':
                choices = _GRID_BOUNDS[dim][1]
                if not any(abs(v - c) <= _GRID_TOL for c in choices):
                    raise ValueError(
                        'grid space dimension %r value %r outside Table 3.2 '
                        'choices %s' % (dim, v, list(choices)))
            else:
                lo, hi = _GRID_BOUNDS[dim][1], _GRID_BOUNDS[dim][2]
                if not (lo - _GRID_TOL <= v <= hi + _GRID_TOL):
                    raise ValueError(
                        'grid space dimension %r value %r outside Table 3.2 '
                        'bounds [%s, %s]' % (dim, v, lo, hi))
    return space


def grid_combos(space):
    return [dict(zip(SEARCH_PARAMS, values))
            for values in itertools.product(*(space[dim] for dim in SEARCH_PARAMS))]


def _space_hash(space):
    canonical = json.dumps(space, sort_keys=True)
    return hashlib.md5(canonical.encode()).hexdigest()[:8]


def _fold_by_number(plan, k):
    for f in plan.folds:
        if f.number == k:
            return f
    raise ValueError('fold %d not in plan' % k)


def _trial_seed(seed, k, trial_number):
    return seed + 1000 * k + int(trial_number)


def _evaluate_fold(params, k, nfm, fold, edge_index, edge_weight, data_list,
                   seed, trial_number, device=None, edge_feature=False,
                   label_smoothing=0.0, history_path=None):
    s = _trial_seed(seed, k, trial_number)
    model_kwargs, train_config = config_from_params(params)
    model_kwargs['in_channels'] = int(nfm.n_features_per_node)
    model_kwargs['edge_feature'] = bool(edge_feature)
    train_config['sampler_seed'] = s
    if label_smoothing:
        train_config['label_smoothing'] = float(label_smoothing)
    set_seed(s)
    model = GATv2Model(**model_kwargs)
    res = fit(model, nfm, fold, edge_index, edge_weight,
              config=train_config, device=device, data_list=data_list,
              history_path=history_path)
    auc = res.best_auc
    try:
        del model, res
    except NameError:  # pragma: no cover
        pass
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    value = float(auc) if np.isfinite(auc) else -1.0
    return value


def _make_objective(k, nfm, graphs, plan, seed=SEED, device=None,
                    topology_hpo=False, te_mean_k=None,
                    edge_feature=False, pos_weight_hpo=False,
                    label_smoothing=0.0):
    fold = _fold_by_number(plan, k)
    edge_index, edge_weight = graphs[k]
    data_list = build_gat_data_list(nfm, edge_index, edge_weight)
    if topology_hpo:
        if te_mean_k is None or k not in te_mean_k:
            raise ValueError('--topology-hpo needs the sliced TE means for '
                             'the fold being searched (graph.fold_graphs.'
                             'sliced_te_means)')
        n_nodes = int(data_list[0].x.shape[0])
        te_mean = te_mean_k[k]

    def objective(trial):
        build_trial_config(trial, topology_hpo=topology_hpo,
                           pos_weight_hpo=bool(pos_weight_hpo))
        params = dict(trial.params)
        if topology_hpo:
            topo = {kk[len('topo_'):]: v for kk, v in params.items()
                    if kk.startswith('topo_')}
            top = {'mode': topo['mode'], 'k': topo['k'],
                   'directed': topo['directed']}
            ei, ew = graph_for(te_mean, top, n_nodes)
            dl = build_gat_data_list(nfm, ei, ew)
        else:
            ei, ew, dl = edge_index, edge_weight, data_list
        return _evaluate_fold(params, k, nfm, fold, ei, ew, dl, seed,
                              trial.number, device=device,
                              edge_feature=edge_feature,
                              label_smoothing=label_smoothing)

    return objective


def _make_cv_objective(nfm, graphs, plan, seed=SEED, device=None, folds=None,
                       edge_feature=False, pos_weight_hpo=False,
                       label_smoothing=0.0, topology_hpo=False,
                       te_mean_k=None):
    fold_numbers = [f.number for f in plan.folds]
    if folds is not None:
        fold_numbers = [k for k in fold_numbers if k in folds]
    if not fold_numbers:
        raise ValueError('CV study needs at least one fold')
    folds_by_k = {f.number: f for f in plan.folds}
    assets = {}
    for k in fold_numbers:
        ei, ew = graphs[k]
        assets[k] = (ei, ew, build_gat_data_list(nfm, ei, ew))
    n = len(fold_numbers)

    def objective(trial):
        import optuna

        build_trial_config(trial, topology_hpo=topology_hpo,
                           pos_weight_hpo=bool(pos_weight_hpo))
        params = dict(trial.params)
        aucs = []
        for i, k in enumerate(fold_numbers):
            ei, ew, dl = assets[k]
            if topology_hpo:
                topo = {kk[len('topo_'):]: v for kk, v in params.items()
                        if kk.startswith('topo_')}
                top = {'mode': topo['mode'], 'k': topo['k'],
                       'directed': topo['directed']}
                ei, ew = graph_for(te_mean_k[k], top, int(dl[0].x.shape[0]))
                dl = build_gat_data_list(nfm, ei, ew)
            aucs.append(_evaluate_fold(
                params, k, nfm, folds_by_k[k], ei, ew, dl, seed,
                trial.number, device=device, edge_feature=edge_feature,
                label_smoothing=label_smoothing))
            try:
                best = trial.study.best_value
            except (ValueError, RuntimeError):
                best = float('-inf')
            remaining = n - (i + 1)
            upper = (float(np.sum(aucs)) + remaining) / n
            if upper < best:
                raise optuna.TrialPruned()
        mean = float(np.mean(aucs))
        trial.set_user_attr('std_auc', float(np.std(aucs)))
        trial.set_user_attr('fold_aucs', [float(a) for a in aucs])
        trial.set_user_attr('fold_numbers', list(fold_numbers))
        trial.set_user_attr('sampler_seed', _trial_seed(seed, 0, trial.number))
        return mean

    return objective


def _mechanism_suffix(plan=None, include_late=False, edge_feature=False,
                      topology_hpo=False, delta_features=False, tag='',
                      pos_weight_hpo=False, label_smoothing=False,
                      n_splits=10):
    suffix = '_late' if include_late else ''
    suffix += ('_ef' if edge_feature else '') \
        + ('_topo' if topology_hpo else '') \
        + ('_pw' if pos_weight_hpo else '') \
        + ('_delta' if delta_features else '') \
        + ('_ls' if label_smoothing else '') + tag
    n = plan.n_splits if plan is not None else n_splits
    if n != 10 and n not in (1, 3):
        suffix += '_f8'
    return suffix


def _modality_tag(modality='eeg_ecg'):
    modality = 'eeg_ecg' if not modality else str(modality)
    return '' if modality == 'eeg_ecg' else '_' + modality


def _modality_study_name(modality='eeg_ecg'):
    modality = 'eeg_ecg' if not modality else str(modality)
    return 'gat_cv' if modality == 'eeg_ecg' else 'gat_cv_' + modality


def cv_db_name(seed, pid_tag, suffix=''):
    return 'study_cv_s%d_%s%s.db' % (seed, pid_tag, suffix)


def _warn_stale_fold_studies(hpo_dir):
    stale = sorted(p.name for p in Path(hpo_dir).glob('study_fold_*.db'))
    if stale:
        log.warning(
            'IGNORING %d stale per-fold HPO stud%s (the search now uses ONE '
            'study "gat_cv"): %s', len(stale),
            'y' if len(stale) == 1 else 'ies', ', '.join(stale))


def study_db_name(k, seed, pid_tag, include_late=False, edge_feature=False,
                  topology_hpo=False, delta_features=False, tag='',
                  n_splits=10, plan=None, label_smoothing=False):
    suffix = _mechanism_suffix(plan=None, include_late=include_late,
                               edge_feature=edge_feature,
                               topology_hpo=topology_hpo,
                               delta_features=delta_features, tag=tag,
                               label_smoothing=label_smoothing,
                               n_splits=(plan.n_splits if plan is not None
                                         else n_splits))
    return 'study_fold_%d_s%d_%s%s.db' % (k, seed, pid_tag, suffix)


def run_cv_study(nfm, graphs, plan, n_trials=CV_TRIALS_DEFAULT, seed=SEED,
                 device=None, hpo_dir=HPO_DIR, folds=None, include_late=False,
                 topology_hpo=False, te_mean_k=None, edge_feature=False,
                 tag='', delta_features=False, pos_weight_hpo=False,
                 label_smoothing=0.0, modality='eeg_ecg'):
    import optuna
    from optuna.samplers import TPESampler
    from optuna.storages import RDBStorage

    hpo_dir = Path(hpo_dir)
    hpo_dir.mkdir(parents=True, exist_ok=True)
    _warn_stale_fold_studies(hpo_dir)
    pid_tag = _pids_tag(plan_patients(plan))
    mod_tag = _modality_tag(modality)
    suffix = _mechanism_suffix(plan=plan, include_late=include_late,
                               edge_feature=edge_feature,
                               topology_hpo=topology_hpo,
                               delta_features=delta_features,
                               tag=str(tag or '') + mod_tag,
                               pos_weight_hpo=bool(pos_weight_hpo),
                               label_smoothing=bool(label_smoothing))
    db_path = hpo_dir / cv_db_name(seed, pid_tag, suffix)
    storage = RDBStorage(url='sqlite:///%s' % db_path)
    sampler = TPESampler(seed=seed)
    study = optuna.create_study(
        storage=storage, study_name=_modality_study_name(modality),
        direction='maximize', sampler=sampler, load_if_exists=True)
    objective = _make_cv_objective(
        nfm, graphs, plan, seed=seed, device=device, folds=folds,
        edge_feature=edge_feature, pos_weight_hpo=bool(pos_weight_hpo),
        label_smoothing=float(label_smoothing), topology_hpo=topology_hpo,
        te_mean_k=te_mean_k)
    study.optimize(objective, n_trials=int(n_trials))
    if int(n_trials) == 0:
        completed = [t for t in study.trials
                     if t.state == optuna.trial.TrialState.COMPLETE]
        if not completed:
            raise ValueError(
                'n_trials=0 reuses the CV study, but %s holds no completed '
                'trials. Run the search first (e.g. --trials 50) or pass a '
                'positive --trials value.' % db_path.name)
    return study


def run_fold_study(k, nfm, graphs, plan, n_trials=TRIALS_DEFAULT, seed=SEED,
                   device=None, hpo_dir=HPO_DIR, include_late=False,
                   topology_hpo=False, te_mean_k=None,
                   edge_feature=False, tag='', delta_features=False,
                   pos_weight_hpo=False, label_smoothing=0.0,
                   modality='eeg_ecg'):
    return run_cv_study(
        nfm, graphs, plan, n_trials=n_trials, seed=seed, device=device,
        hpo_dir=hpo_dir, include_late=include_late,
        topology_hpo=topology_hpo, te_mean_k=te_mean_k,
        edge_feature=edge_feature, tag=tag, delta_features=delta_features,
        pos_weight_hpo=pos_weight_hpo, label_smoothing=label_smoothing,
        modality=modality)


@dataclasses.dataclass
class CVSearch:
    search: str
    best_params: dict
    best_auc: float
    best_std: float
    best_number: int
    best_seed: int
    n_trials: int
    fold_aucs: list


def run_cv_search(nfm, graphs, plan, n_trials=CV_TRIALS_DEFAULT, seed=SEED,
                  device=None, hpo_dir=HPO_DIR, folds=None, include_late=False,
                  topology_hpo=False, te_mean_k=None, edge_feature=False,
                  tag='', delta_features=False, pos_weight_hpo=False,
                  label_smoothing=0.0, modality='eeg_ecg'):
    import optuna
    study = run_cv_study(
        nfm, graphs, plan, n_trials=n_trials, seed=seed, device=device,
        hpo_dir=hpo_dir, folds=folds, include_late=include_late,
        topology_hpo=topology_hpo, te_mean_k=te_mean_k,
        edge_feature=edge_feature, tag=tag, delta_features=delta_features,
        pos_weight_hpo=pos_weight_hpo, label_smoothing=label_smoothing,
        modality=modality)
    completed = [t for t in study.trials
                 if t.state == optuna.trial.TrialState.COMPLETE]
    if not completed:
        return CVSearch(search='optuna', best_params={}, best_auc=-1.0,
                        best_std=float('nan'), best_number=-1, best_seed=-1,
                        n_trials=0, fold_aucs=[])
    best = study.best_trial
    return CVSearch(
        search='optuna', best_params=dict(best.params),
        best_auc=float(best.value),
        best_std=float(best.user_attrs.get('std_auc', float('nan'))),
        best_number=int(best.number),
        best_seed=int(best.user_attrs.get('sampler_seed',
                                         _trial_seed(seed, 0, best.number))),
        n_trials=len(completed),
        fold_aucs=list(best.user_attrs.get('fold_aucs', [])))



@dataclasses.dataclass
class FoldSearch:
    fold: int
    search: str
    best_params: dict
    best_auc: float
    best_number: int
    best_seed: int
    n_trials: int


def run_fold_grid(k, nfm, graphs, plan, max_combos=0, seed=SEED, device=None,
                  hpo_dir=HPO_DIR, grid_json=None, include_late=False,
                  topology_hpo=False, te_mean_k=None, label_smoothing=0.0,
                  edge_feature=False, tag='', delta_features=False,
                  history_path=None):
    space = load_grid_space(grid_json)
    if topology_hpo:
        raise ValueError('--topology-hpo is optuna-only for now: the fixed '
                         'grid space (source/config/grid_space.json) does not carry '
                         'topology dims, and growing it changes the space md5 '
                         '(incomparable combos). Re-run with --search optuna.')
    combos = grid_combos(space)
    hpo_dir = Path(hpo_dir)
    hpo_dir.mkdir(parents=True, exist_ok=True)
    pid_tag = _pids_tag(plan_patients(plan))
    space_hash = _space_hash(space)
    grid_path = Path(grid_json) if grid_json else GRID_JSON_DEFAULT
    suffix = _mechanism_suffix(plan=plan, include_late=include_late,
                               edge_feature=edge_feature,
                               topology_hpo=topology_hpo,
                               delta_features=delta_features, tag=tag)
    path = hpo_dir / ('grid_fold_%d_s%d_%s_%s%s.json'
                      % (k, seed, space_hash, pid_tag, suffix))

    if path.exists():
        with open(path, encoding='utf-8') as fh:
            records = json.load(fh).get('records', [])
    else:
        records = []

    done_numbers = {int(r['number']) for r in records}
    remaining = [i for i in range(len(combos)) if i not in done_numbers]
    to_run = remaining[:max_combos] if max_combos and max_combos > 0 else remaining
    log.info('fold %d grid: %d combos total, %d already done, %d to run now',
             k, len(combos), len(done_numbers), len(to_run))

    fold = _fold_by_number(plan, k)
    edge_index, edge_weight = graphs[k]
    data_list = build_gat_data_list(nfm, edge_index, edge_weight)

    for number in to_run:
        params = combos[number]
        s = _trial_seed(seed, k, number)
        model_kwargs, train_config = config_from_params(params)
        model_kwargs['in_channels'] = int(nfm.n_features_per_node)
        model_kwargs['edge_feature'] = bool(edge_feature)
        train_config['sampler_seed'] = s
        if label_smoothing:
            train_config['label_smoothing'] = float(label_smoothing)
        set_seed(s)
        model = GATv2Model(**model_kwargs)
        res = fit(model, nfm, fold, edge_index, edge_weight,
                  config=train_config, device=device, data_list=data_list,
                  history_path=history_path)
        auc = res.best_auc
        value = float(auc) if np.isfinite(auc) else -1.0
        try:
            del model, res
        except NameError:
            pass
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        records.append({'number': int(number), 'seed': int(s),
                        'value': value, 'params': params})
        save_json(path, {
            'fold': k, 'search': 'grid', 'seed': seed, 'pid_tag': pid_tag,
            'space_hash': space_hash, 'grid_json': str(grid_path),
            'n_combos': len(combos), 'records': records,
        })
        log.info('fold %d grid combo %d/%d: auc %.4f', k, number,
                 len(combos), value)

    best = None
    for r in sorted(records, key=lambda r: int(r['number'])):
        if best is None or float(r['value']) > float(best['value']):
            best = r
    if best is None:
        return FoldSearch(fold=k, search='grid', best_params={}, best_auc=-1.0,
                          best_number=-1, best_seed=-1, n_trials=0)
    return FoldSearch(fold=k, search='grid', best_params=dict(best['params']),
                      best_auc=float(best['value']),
                      best_number=int(best['number']),
                      best_seed=int(best['seed']), n_trials=len(records))


def run_fold_search(k, nfm, graphs, plan, search=DEFAULT_SEARCH,
                    n_trials=TRIALS_DEFAULT, max_combos=0, seed=SEED,
                    device=None, hpo_dir=HPO_DIR, grid_json=None,
                    include_late=False, topology_hpo=False, te_mean_k=None,
                    edge_feature=False, tag='', delta_features=False,
                    pos_weight_hpo=False, modality='eeg_ecg'):
    if search == 'grid':
        if n_trials != TRIALS_DEFAULT:
            raise ValueError(
                'search=\'grid\' ignores n_trials (got %r): grid reuse is '
                'controlled by max_combos, and max_combos=0 means NO CAP, not '
                '"reuse". Pass n_trials=%d or switch to search=\'optuna\'.'
                % (n_trials, TRIALS_DEFAULT))
        return run_fold_grid(k, nfm, graphs, plan, max_combos=max_combos,
                             seed=seed, device=device, hpo_dir=hpo_dir,
                             grid_json=grid_json, include_late=include_late,
                             topology_hpo=topology_hpo, te_mean_k=te_mean_k,
                             edge_feature=edge_feature, tag=tag,
                             delta_features=delta_features)
    if search == 'optuna':
        import optuna
        from optuna.storages import RDBStorage
        pid_tag = _pids_tag(plan_patients(plan))
        mod_tag = _modality_tag(modality)
        suffix = _mechanism_suffix(
            plan=plan, include_late=include_late,
            edge_feature=edge_feature, topology_hpo=topology_hpo,
            delta_features=delta_features, tag=str(tag or '') + mod_tag,
            pos_weight_hpo=bool(pos_weight_hpo))
        existing = 0
        db_path = Path(hpo_dir) / cv_db_name(seed, pid_tag, suffix)
        if db_path.exists():
            try:
                old = optuna.load_study(
                    study_name=_modality_study_name(modality),
                    storage=RDBStorage(url='sqlite:///%s' % db_path))
                existing = len([t for t in old.trials
                                if t.state == optuna.trial.TrialState.COMPLETE])
            except Exception:  # pragma: no cover
                existing = 0
        cv = run_cv_search(
            nfm, graphs, plan, n_trials=max(0, int(n_trials) - existing),
            seed=seed, device=device, hpo_dir=hpo_dir,
            include_late=include_late, topology_hpo=topology_hpo,
            te_mean_k=te_mean_k, edge_feature=edge_feature, tag=tag,
            delta_features=delta_features,
            pos_weight_hpo=bool(pos_weight_hpo), modality=modality)
        return FoldSearch(fold=k, search='optuna',
                          best_params=cv.best_params,
                          best_auc=cv.best_auc,
                          best_number=cv.best_number,
                          best_seed=cv.best_seed,
                          n_trials=cv.n_trials)
    raise ValueError('unknown search backend %r (choose from %s)'
                     % (search, ', '.join(SEARCHES)))



def _open_cv_studies(hpo_dir, seed=SEED, pid_tag=None, include_late=False,
                     delta_features=False, modality='eeg_ecg'):
    import optuna
    from optuna.storages import RDBStorage

    hpo_dir = Path(hpo_dir)
    suffix = '_late' if include_late else ''
    if delta_features:
        suffix += '_delta'
    suffix += _modality_tag(modality)
    _SALTS = ('_late', '_ef', '_topo', '_delta', '_mlp')
    pattern = 'study_cv_s%d_*%s.db' % (seed, suffix)
    if pid_tag:
        pattern = 'study_cv_s%d_%s%s.db' % (seed, pid_tag, suffix)
    for db in sorted(hpo_dir.glob(pattern)):
        if not suffix and not pid_tag \
                and any(db.stem.endswith(s) for s in _SALTS):
            continue
        try:
            storage = RDBStorage(url='sqlite:///%s' % db)
            study = optuna.load_study(
                study_name=_modality_study_name(modality), storage=storage)
        except Exception:  # pragma: no cover
            log.warning('skip unreadable CV study %s', db.name)
            continue
        yield study


def summarize(hpo_dir=HPO_DIR, seed=SEED, pid_tag=None, search=DEFAULT_SEARCH,
              include_late=False, delta_features=False, n_splits=10,
              tag='', modality='eeg_ecg'):
    if search == 'grid':
        return _summarize_grid(hpo_dir=hpo_dir, seed=seed, pid_tag=pid_tag,
                               include_late=include_late,
                               delta_features=delta_features, tag=tag,
                               n_splits=n_splits)
    if search == 'optuna':
        return _summarize_optuna(hpo_dir=hpo_dir, seed=seed, pid_tag=pid_tag,
                                 include_late=include_late,
                                 delta_features=delta_features, tag=tag,
                                 n_splits=n_splits, modality=modality)
    raise ValueError('unknown search backend %r (choose from %s)'
                     % (search, ', '.join(SEARCHES)))


def _summarize_optuna(hpo_dir=HPO_DIR, seed=SEED, pid_tag=None,
                      include_late=False, delta_features=False,
                      n_splits=10, tag='', modality='eeg_ecg'):
    import optuna
    mod_tag = _modality_tag(modality)
    suffix = _mechanism_suffix(plan=None, include_late=include_late,
                               delta_features=delta_features,
                               tag=str(tag or '') + mod_tag,
                               n_splits=n_splits)

    hpo_dir = Path(hpo_dir)
    studies = list(_open_cv_studies(hpo_dir, seed=seed, pid_tag=pid_tag,
                                    include_late=include_late,
                                    delta_features=delta_features,
                                    modality=modality))
    if len(studies) > 1:
        log.warning('found %d CV study DBs; summarizing the one with the '
                    'most trials', len(studies))
    study = max(studies, key=lambda s: len(s.trials)) if studies else None

    fold_rows, trial_rows = {}, []
    mean_auc = std_auc = None
    best_params = None
    best_number = best_seed = None
    n_trials = 0
    if study is not None:
        completed = [t for t in study.trials
                     if t.state == optuna.trial.TrialState.COMPLETE]
        n_trials = len(completed)
        if completed:
            best = study.best_trial
            best_params = dict(best.params)
            best_number = int(best.number)
            best_seed = int(best.user_attrs.get(
                'sampler_seed', _trial_seed(seed, 0, best.number)))
            mean_auc = float(best.value)
            fold_aucs = list(best.user_attrs.get('fold_aucs', []))
            fold_numbers = list(best.user_attrs.get(
                'fold_numbers', range(1, len(fold_aucs) + 1)))
            std_auc = best.user_attrs.get('std_auc')
            if std_auc is None and fold_aucs:
                std_auc = float(np.std(fold_aucs))
            for k, auc in zip(fold_numbers, fold_aucs):
                fold_rows[str(int(k))] = {
                    'n_trials': n_trials,
                    'best_auc': float(auc),
                    'best_number': best_number,
                    'best_seed': _trial_seed(seed, int(k), best_number),
                    'best_params': best_params,
                }
        for t in completed:
            trial_rows.append({
                'number': int(t.number),
                'value': None if t.value is None else float(t.value),
                'std_auc': t.user_attrs.get('std_auc'),
                **dict(t.params)})

    summary = {
        'seed': seed,
        'n_folds': len(fold_rows),
        'folds': fold_rows,
        'mean_auc': mean_auc,
        'std_auc': std_auc,
        'best_params': best_params,
        'n_trials': n_trials,
        'best_number': best_number,
        'best_seed': best_seed,
    }
    save_json(hpo_dir / ('hpo_summary%s.json' % suffix), summary)

    csv_path = hpo_dir / ('all_trials%s.csv' % suffix)
    if trial_rows:
        pd.DataFrame(trial_rows).to_csv(csv_path, index=False)
    elif csv_path.exists():
        csv_path.unlink()
    return summary


def _summarize_grid(hpo_dir=HPO_DIR, seed=SEED, pid_tag=None,
                    include_late=False, delta_features=False,
                    n_splits=10, tag=''):
    hpo_dir = Path(hpo_dir)
    suffix = _mechanism_suffix(plan=None, include_late=include_late,
                               delta_features=delta_features, tag=tag,
                               n_splits=n_splits)
    pattern = 'grid_fold_*_s%d_*%s.json' % (seed, suffix)
    if pid_tag:
        pattern = 'grid_fold_*_s%d_%s%s.json' % (seed, pid_tag, suffix)

    by_fold = {}
    for path in sorted(hpo_dir.glob(pattern)):
        if not suffix and not pid_tag \
                and any(path.stem.endswith(s) for s in ('_late', '_ef',
                                                        '_topo', '_delta',
                                                        '_mlp')):
            continue
        k = int(path.stem.split('_')[2])
        by_fold.setdefault(k, []).append(path)

    fold_rows, aucs = {}, []
    trial_rows = []
    for k, paths in sorted(by_fold.items()):
        groups = {}
        for path in paths:
            with open(path, encoding='utf-8') as fh:
                state = json.load(fh)
            groups.setdefault(state.get('space_hash', ''),
                              []).extend(state.get('records', []))
        if len(groups) > 1:
            log.warning('fold %d: %d grid space hashes present; using the '
                        'largest group', k, len(groups))
        space_hash = max(groups, key=lambda h: (len(groups[h]), h))
        records = groups[space_hash]
        if not records:
            continue
        best = None
        for r in sorted(records, key=lambda r: int(r['number'])):
            if best is None or float(r['value']) > float(best['value']):
                best = r
        aucs.append(float(best['value']))
        fold_rows[str(k)] = {
            'n_trials': len(records),
            'best_auc': float(best['value']),
            'best_number': int(best['number']),
            'best_seed': int(best['seed']),
            'best_params': best['params'],
        }
        for r in records:
            trial_rows.append({'fold': int(k), 'number': int(r['number']),
                               'value': None if r['value'] is None
                               else float(r['value']),
                               **dict(r['params'])})

    summary = {
        'seed': seed,
        'n_folds': len(fold_rows),
        'folds': fold_rows,
        'mean_auc': float(np.mean(aucs)) if aucs else None,
        'std_auc': float(np.std(aucs)) if aucs else None,
    }
    save_json(hpo_dir / ('hpo_summary_grid%s.json' % suffix), summary)

    csv_path = hpo_dir / ('grid_trials%s.csv' % suffix)
    if trial_rows:
        pd.DataFrame(trial_rows).to_csv(csv_path, index=False)
    elif csv_path.exists():
        csv_path.unlink()
    return summary


def _print_summary(summary):
    if not summary['folds']:
        print('hpo: no studies ready in %s' % HPO_DIR)
        return
    print('%-6s | %7s | %9s | %9s | %s'
          % ('fold', 'trials', 'best_auc', 'best_seed', 'best(config drops)'))
    for k, r in sorted(summary['folds'].items(), key=lambda kv: int(kv[0])):
        b = r['best_params']
        cfg = 'bs=%s ep=%s lr=%.2g hidden=%s lay=%s hd=%s dr=%.2f wd=%.2g mask=%.1f' % (
            b['batch_size'], b['max_epochs'], b['lr'], b['hidden'],
            b['n_layers'], b['n_heads'], b['dropout'], b['weight_decay'],
            b['artificial_mask_prob'])
        print('%-6s | %7d | %9.4f | %9d | %s'
              % (k, r['n_trials'], r['best_auc'], r['best_seed'], cfg))
    if summary['folds']:
        print('mean AUC %.4f +/- %.4f (fold-mean of the best trial)'
              % (summary['mean_auc'], summary['std_auc']))



def run_hpo(plan, nfm, store, n_trials=TRIALS_DEFAULT, folds=None,
            topology=None, modality='eeg_ecg', seed=SEED, device=None,
            hpo_dir=HPO_DIR, search=DEFAULT_SEARCH, max_combos=0,
            grid_json=None, include_late=False, delta_features=False):
    topo = dict(DEFAULT_TOPOLOGY, **(topology or {}))
    graphs = build_fold_graphs(store, plan, topo, modality)

    avail = sorted(f.number for f in plan.folds)
    selected = avail if not folds else [k for k in avail if k in folds]
    for k in avail:
        if k not in selected:
            log.info('fold %d skipped (out of --folds range)', k)

    if search == 'optuna':
        log.info('=== CV HPO start: %d trial(s) x %d fold(s) ===',
                 n_trials, len(selected))
        run_cv_study(plan=plan, nfm=nfm, graphs=graphs, n_trials=n_trials,
                     seed=seed, device=device, hpo_dir=hpo_dir,
                     folds=set(selected), include_late=include_late,
                     delta_features=delta_features, modality=modality)
    else:
        for k in selected:
            log.info('=== fold %d: HPO start ===', k)
            run_fold_search(k, nfm, graphs, plan, search=search,
                            n_trials=n_trials, max_combos=max_combos,
                            seed=seed, device=device, hpo_dir=hpo_dir,
                            grid_json=grid_json,
                            include_late=include_late,
                            delta_features=delta_features)

    summary = summarize(hpo_dir=hpo_dir, seed=seed,
                        pid_tag=_pids_tag(plan_patients(plan)), search=search,
                        include_late=include_late,
                        delta_features=delta_features, modality=modality)
    _print_summary(summary)
    return summary


def _parse_folds(spec):
    if not spec:
        return None
    out = set()
    for part in spec.split(','):
        part = part.strip()
        if '-' in part:
            a, b = part.split('-')
            out.update(range(int(a), int(b) + 1))
        else:
            out.add(int(part))
    return out


def _parse_args(argv=None):
    ap = argparse.ArgumentParser(
        description='Per-fold HPO over Table 3.2 (grid or Optuna backend, '
                    'Step 5)')
    ap.add_argument('--search', default=DEFAULT_SEARCH, choices=SEARCHES,
                    help='search backend per fold (default %s)'
                         % DEFAULT_SEARCH)
    ap.add_argument('--trials', type=int, default=TRIALS_DEFAULT,
                    help='Optuna backend only: NEW trials for the single '
                         'fold-mean study in this invocation (default %d). '
                         '0 = reuse the existing study. Ignored by '
                         '--search grid (--max-combos governs)'
                         % TRIALS_DEFAULT)
    ap.add_argument('--max-combos', type=int, default=0,
                    help='grid backend: max NEW combos per fold per '
                         'invocation (0 = all remaining)')
    ap.add_argument('--folds', default=None,
                    help='fold range, e.g. "1-3" / "1,3,5" (default: all)')
    ap.add_argument('--modality', default='eeg_ecg', choices=MODALITIES)
    ap.add_argument('--jobs', type=int, default=8,
                    help='workers for the TE precompute (only if cache is cold)')
    ap.add_argument('--seed', type=int, default=SEED)
    ap.add_argument('--limit', type=int, default=0,
                    help='smoke: balanced mini-plan over N patients (>=20)')
    ap.add_argument('--full', action='store_true',
                    help='real 273 plan (full TE precompute if cache is cold)')
    ap.add_argument('--late-window', action='store_true',
                    help='search the union objective (early + 24-48h late '
                         'windows); writes _late-tagged artifacts, never '
                         'touches the early-window HPO runs')
    ap.add_argument('--delta-features', action='store_true',
                    help='tier-3: per-patient late-minus-early relative '
                         'band power per EEG node (node dims 4 -> 8; '
                         'requires the late window)')
    args = ap.parse_args(argv)
    return args


def main(argv=None):
    args = _parse_args(argv)

    logging.basicConfig(level=logging.INFO, format='%(message)s')

    md = load_patient_outcomes()
    if args.full:
        plan = build_plan(md)
        log.info('full mode: plan 273 (holdout %d + pool %d, %d folds)',
                 len(plan.test_patients), len(plan.cv_pool_patients),
                 len(plan.folds))
    elif args.limit >= 20:
        half = args.limit // 2
        good = md[md['outcome_label'] == 0].iloc[:half]
        poor = md[md['outcome_label'] == 1].iloc[:half]
        plan = build_plan(pd.concat([good, poor]), n_splits=3)
        log.info('smoke plan: %d balanced patients (%d folds + holdout)',
                 len(plan_patients(plan)), len(plan.folds))
    else:
        print('nothing to do: use --full or --limit N (>=20)')
        return 0

    import features.parquet_loader as pl
    sub = pl.load_features(strict=False)
    sub = sub[sub['Patient_ID'].isin(plan_patients(plan))]
    nfm = build_training_nfm(sub, args.modality, include_late=args.late_window,
                             validity=pl.load_validity(),
                             delta_features=bool(
                                 getattr(args, 'delta_features', False)))

    store = precompute_plan_te(plan, jobs=args.jobs)
    folds = _parse_folds(args.folds)
    run_hpo(plan, nfm, store, n_trials=args.trials, folds=folds,
            modality=args.modality, seed=args.seed, search=args.search,
            max_combos=args.max_combos, include_late=args.late_window,
            delta_features=bool(getattr(args, 'delta_features', False)))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())