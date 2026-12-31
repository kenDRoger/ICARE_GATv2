"""5x5 repeated stratified CV for the tuned 1-D ResNet arm (S11).

Mirror of ``run_repeated_cv_rf.py`` / ``run_repeated_cv_modality.py``: the same
``repeated_cv.build_repeated_plan`` (5 repetitions x 5 folds = 25 evaluation
folds over ALL 269 scored patients, no holdout), the same aggregation
(``repeated_cv.aggregate_auc``) and the same artifact schema/key names, so the
paired statistics can read this arm without a shim.

Differences that are the arm's own:
  * the model is the 1-D ResNet trained from scratch with the SELECTED TUNED
    configuration read from ``results/hpo/resnet_tuned_s42.json`` — never the
    published default (S11);
  * per-fold seeds follow the ResNet convention ``seed + 1000 * fold_index``
    with ``fold_index`` running 0..24 over the 25 evaluation folds;
  * training tensors stay on the host and only batches move to the device
    (S7).

Writes exactly one file: ``results/reports/repeated_cv_resnet_tuned_s42.json``.
No ``__shard-*`` file, no per-fold history file, no other arm's path.

Run:
    .venv/bin/python source/lib/run_repeated_cv_resnet.py --dry-run
    .venv/bin/python source/lib/run_repeated_cv_resnet.py          # NOT yet run
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

SRC = Path(__file__).resolve().parent
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import features.parquet_loader as pl  # noqa: E402
import repeated_cv  # noqa: E402
from dataset import SignalClipDataset  # noqa: E402
from paths import HPO_DIR, PROJECT_ROOT, REPORTS_DIR, ensure_dirs  # noqa: E402
from run_experiments import (_build_nfm, _resnet_clip_rows,  # noqa: E402
                             load_patient_outcomes)
from run_tuned_resnet import (MODEL_TAG, MODALITY, fit_fold_split,  # noqa: E402
                              load_grid, release, trial_cfg)
from train import _resolve_device  # noqa: E402

log = logging.getLogger('repeated_cv_resnet_tuned')

N_REPEATS = repeated_cv.N_REPEATS
N_SPLITS = repeated_cv.N_SPLITS
SEED = 42
SELECTION = ('selected tuned configuration from results/hpo/'
             'resnet_tuned_s{seed}.json (grid winner, S4/S11)')
NOTE = ('stability result reported alongside the 10-fold CV and the holdout; '
        'never a replacement')


def fold_seed(seed, fold_index):
    return int(seed) + 1000 * int(fold_index)


_ARTIFACT_REL = 'results/reports/repeated_cv_resnet_tuned_s%d.json'
_SEARCH_REL = 'results/hpo/resnet_tuned_s%d.json'


def artifact_path(seed=SEED, root=None):
    rel = _ARTIFACT_REL % int(seed)
    if root is None:
        return Path(REPORTS_DIR) / Path(rel).name
    return Path(root) / rel


def search_log_path(seed=SEED, root=None):
    rel = _SEARCH_REL % int(seed)
    if root is None:
        return Path(HPO_DIR) / Path(rel).name
    return Path(root) / rel


def load_tuned_config(path):
    path = Path(path)
    if not path.exists():
        raise SystemExit(
            'tuned configuration not found: %s\nrun source/lib/run_tuned_resnet.py '
            'first — S11 evaluates the SELECTED tuned configuration, not the '
            'published default' % path)
    payload = json.loads(path.read_text(encoding='utf-8'))
    params = payload.get('best_params') or {}
    missing = [k for k in ('lr', 'dropout', 'weight_decay') if k not in params]
    if missing:
        raise SystemExit('%s carries no best_params for %s (has %s)'
                         % (path, missing, sorted(params)))
    return dict(params)


def payload(rep, agg, fold_aucs, seed, selection, note):
    return {
        'model': MODEL_TAG,
        'modality': MODALITY,
        'seed': int(seed),
        'n_repeats': rep.n_repeats,
        'n_splits': rep.n_splits,
        'n_folds': agg['n_folds'],
        'n_patients': int(len(rep.patients)),
        'mean_auc': agg['mean_auc'],
        'sd_across_repeats': agg['sd_across_repeats'],
        'sd_across_folds': agg['sd_across_folds'],
        'repeat_means': agg['repeat_means'],
        'fold_aucs': fold_aucs,
        'selection': selection,
        'note': note,
    }


def describe(rep, config_path, out_path, seed=SEED):
    lines = [
        'repeated CV, tuned 1-D ResNet (S11) — DRY RUN: no training, no '
        'file written',
        'plan: %d repetitions x %d folds = %d evaluation folds over %d '
        'patients (no holdout)'
        % (rep.n_repeats, rep.n_splits, len(rep.folds), len(rep.patients)),
        'repeat seeds: %s'
        % ', '.join(str(r.seed) for r in rep.repeats),
        'per-fold seed: seed + 1000 * fold_index (fold_index 0..%d) -> %s'
        % (len(rep.folds) - 1,
           ', '.join(str(fold_seed(seed, n))
                     for n in (0, 1, len(rep.folds) - 1))),
    ]
    for rep_i in rep.repeats:
        lines.append('  repeat %d (seed %d): %s'
                     % (rep_i.index, rep_i.seed,
                        ' '.join('fold %d val %d pts (%d good / %d poor)'
                                 % (f.number, len(f.val), f.good, f.poor)
                                 for f in rep_i.folds)))
    lines += [
        'configuration source (SELECTED tuned, not the published default): '
        '%s [%s]' % (config_path, 'found' if config_path.exists()
                     else 'missing — run source/lib/run_tuned_resnet.py first'),
        'artifact: %s [%s]'
        % (out_path, 'EXISTS' if out_path.exists() else 'free'),
        'this entry point writes no other file (no __shard-*, no per-fold '
        'history file)',
    ]
    return '\n'.join(lines)


def run(rep, nfm, full_ds, args, grid, params, seed):
    fold_aucs = []
    for index, fold in enumerate(rep.folds):
        cfg = trial_cfg(grid, params, seed, index)
        bundle = fit_fold_split(rep, fold, nfm, full_ds, args, cfg)
        fold_aucs.append(float(bundle['fitted']['best_auc']))
        log.info('tuned resnet repeat %d fold %d val AUC %.4f (seed %d)',
                 fold.repeat, fold.number, fold_aucs[-1],
                 cfg['sampler_seed'])
        release(bundle, args.device)
    return fold_aucs


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--seed', type=int, default=SEED)
    ap.add_argument('--device', default='auto', choices=('auto', 'cpu', 'cuda'))
    ap.add_argument('--dry-run', action='store_true',
                    help='print the 5x5 plan over all patients, the seed '
                         'convention, the config source and the artifact, '
                         'then exit without training or writing')
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO,
                        format='%(asctime)s %(message)s', datefmt='%H:%M:%S',
                        stream=sys.stdout, force=True)

    grid = load_grid()
    out_path = artifact_path(args.seed)
    config_path = search_log_path(args.seed)

    md = load_patient_outcomes()
    rep = repeated_cv.build_repeated_plan(
        md['patient_id'], md['outcome_label'], n_repeats=N_REPEATS,
        n_splits=N_SPLITS, seed=int(args.seed))

    if args.dry_run:
        print(describe(rep, config_path, out_path, args.seed))
        return 0

    ensure_dirs()
    params = load_tuned_config(config_path)
    args.device = _resolve_device(None if args.device == 'auto'
                                  else args.device)
    args.mask_concat = False
    started = time.perf_counter()

    sub = pl.load_features(strict=False, reference_patients=rep.patients)
    sub = sub[sub['Patient_ID'].isin(rep.patients)]
    nfm = _build_nfm(sub, MODALITY, SimpleNamespace(late_window=True))
    rows_all, labels_all = _resnet_clip_rows(nfm, np.arange(nfm.n_clips))
    full_ds = SignalClipDataset(rows_all, labels_all, modality=MODALITY,
                                mask_concat=args.mask_concat)

    fold_aucs = run(rep, nfm, full_ds, args, grid, params, args.seed)
    agg = repeated_cv.aggregate_auc(rep, fold_aucs)
    body = payload(rep, agg, fold_aucs, args.seed,
                   SELECTION.format(seed=args.seed) + ': '
                   + json.dumps(params, sort_keys=True),
                   NOTE)
    out_path.write_text(json.dumps(body, indent=2), encoding='utf-8')
    log.info('written %s  mean AUC %.4f (SD repeats %.4f, folds %.4f)',
             out_path.name, body['mean_auc'], body['sd_across_repeats'],
             body['sd_across_folds'])
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
