import argparse
import json
import os
import tempfile
from pathlib import Path

import features.parquet_loader as pl
from cv import build_plan, load_patient_outcomes
from features.node_features import build_training_nfm
from graph.fold_graphs import plan_patients
from models import rf_tuning

MODALITY = 'eeg_ecg'


def load_design(modality=MODALITY, late_window=True):
    plan = build_plan(load_patient_outcomes())
    sub = pl.load_features(strict=True)
    sub = sub[sub['Patient_ID'].isin(plan_patients(plan))]
    nfm = build_training_nfm(sub, modality, include_late=bool(late_window))
    X, y = rf_tuning.design_matrix(nfm)
    return X, y, plan, nfm


def parse_folds(spec):
    if not spec:
        return None
    out = set()
    for part in str(spec).split(','):
        part = part.strip()
        if '-' in part:
            first, last = part.split('-')
            out.update(range(int(first), int(last) + 1))
        else:
            out.add(int(part))
    return out


def run(n_trials=rf_tuning.N_TRIALS, folds=None, seed=rf_tuning.SEED,
        n_jobs=rf_tuning.N_JOBS, modality=MODALITY, out_path=None,
        late_window=True):
    out_path = Path(out_path) if out_path is not None else rf_tuning.DEFAULT_REPORT
    if out_path.exists():
        raise SystemExit('refusing to overwrite existing RF tuning report: %s'
                         % out_path)
    X, y, plan, nfm = load_design(modality, late_window=late_window)
    splits = rf_tuning.plan_folds(plan, nfm, folds)
    print('%s design %s late_window=%s | %d fold(s) | %d trial(s) | '
          'seed %d | out %s'
          % (modality, X.shape, bool(late_window), len(splits), n_trials,
             seed, out_path))
    study = rf_tuning.run_study(X, y, splits, n_trials=n_trials, seed=seed,
                                n_jobs=n_jobs)
    payload = rf_tuning.build_report(study, splits, seed=seed)
    payload['feature_scope'] = ('late_window_union' if late_window
                                else 'early_only')
    payload['design_rows'] = int(X.shape[0])
    payload['design_columns'] = int(X.shape[1])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=str(out_path.parent),
                               prefix=out_path.name + '.', suffix='.tmp')
    try:
        with os.fdopen(fd, 'w', encoding='utf-8') as handle:
            json.dump(payload, handle, indent=2)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, out_path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)
    print('tuned mean val AUC %.4f (untuned holdout %.3f, untuned CV mean '
          '%.4f) over folds %s'
          % (payload['mean_auc'],
             payload['untuned_baseline']['holdout_auc'],
             payload['untuned_baseline']['cv_mean_auc'],
             sorted(payload['fold_aucs'], key=int)))
    return payload


def main(argv=None):
    parser = argparse.ArgumentParser(
        description='Tuned Random Forest search (offline CLI; no pipeline).')
    parser.add_argument('--trials', type=int, default=rf_tuning.N_TRIALS,
                        help='Optuna trials (default %d, the GAT CV budget)'
                             % rf_tuning.N_TRIALS)
    parser.add_argument('--folds', default=None,
                        help='fold subset, e.g. "1-3" / "1,3,5" (default: all)')
    parser.add_argument('--seed', type=int, default=rf_tuning.SEED)
    parser.add_argument('--n-jobs', type=int, default=rf_tuning.N_JOBS,
                        help='RF worker threads (default %d, CPU cap)'
                             % rf_tuning.N_JOBS)
    parser.add_argument('--modality', default=MODALITY)
    parser.add_argument('--out', type=Path, default=rf_tuning.DEFAULT_REPORT)
    args = parser.parse_args(argv)
    run(n_trials=args.trials, folds=parse_folds(args.folds), seed=args.seed,
        n_jobs=args.n_jobs, modality=args.modality, out_path=args.out,
        late_window=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
