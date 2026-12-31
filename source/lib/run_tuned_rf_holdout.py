from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import run_experiments as rx  # noqa: E402
from models.rf_baseline import RfBaseline  # noqa: E402
from models.rf_tuning import TunedRf  # noqa: E402

SEED = 42
UNTUNED_REFERENCE_REPORT = 'holdout_rf_eeg_ecg_s42.json'
TUNED_PARAMS_FILE = rx.HPO_DIR / 'rf_tuned_s42.json'


def _fit_score(clf, X, y, nfm, pool_idx, test_idx):
    clf.fit(X[pool_idx], y[pool_idx])
    probs = clf.predict_proba(X[test_idx])
    return rx._patient_metrics(nfm, test_idx, probs)


def main() -> int:
    rx.ensure_dirs()
    rx.set_seed(SEED)
    tuned = json.loads(TUNED_PARAMS_FILE.read_text())
    params = dict(tuned['best_params'])
    print('tuned params:', params)

    args = rx._parse_args(['--model', 'rf', '--modality', 'eeg_ecg',
                           '--late-window'])
    md = rx.load_patient_outcomes()
    plan = rx.build_plan(md, n_splits=args.n_folds)
    sub = rx.pl.load_features(strict=True,
                              reference_patients=plan.cv_pool_patients)
    sub = sub[sub['Patient_ID'].isin(rx.plan_patients(plan))]
    nfm = rx._build_nfm(sub, 'eeg_ecg', args)
    X, y = rx._rf_design(nfm)
    pool_idx = plan.clips_for(plan.cv_pool_patients, nfm)
    test_idx = plan.clips_for(plan.test_patients, nfm)
    print('pool clips %d | holdout patients %d'
          % (len(pool_idx), len(plan.test_patients)))

    ctrl = _fit_score(RfBaseline(n_estimators=rx.RF_N_ESTIMATORS,
                                 random_state=SEED),
                      X, y, nfm, pool_idx, test_idx)
    ctrl_auc = float(ctrl[0]['auc'])
    ref_path = rx.REPORTS_DIR / UNTUNED_REFERENCE_REPORT
    reference_auc = float(json.loads(ref_path.read_text())['auc'])
    print('control (untuned, same path) holdout AUC %.4f' % ctrl_auc)
    if abs(ctrl_auc - reference_auc) > 1e-9:
        raise SystemExit('control did not reproduce the untuned holdout AUC '
                         '%.6f from %s (got %.6f): pipeline mismatch, '
                         'comparison refused'
                         % (reference_auc, ref_path, ctrl_auc))

    metrics, pids, labels, probs = _fit_score(
        TunedRf(**params, random_state=SEED), X, y, nfm, pool_idx, test_idx)
    print('tuned holdout AUC %.4f' % float(metrics['auc']))

    rx._save_holdout('rf_tuned', 'eeg_ecg', SEED, pids, labels, probs, metrics,
                     {'n_pool_train': int(len(pool_idx)),
                      'tuned_params': params,
                      'selected_by': tuned.get('selection_rule'),
                      'cv_mean_auc': tuned.get('mean_auc'),
                      'untuned_holdout_auc': ctrl_auc,
                      'control_check': 'untuned refit reproduced ' + ref_path.name})
    out = rx.REPORTS_DIR / ('holdout_rf_tuned_eeg_ecg_s42.json')
    print('written:', out)
    print(json.dumps({'auc': float(metrics['auc']),
                      'auprc': float(metrics['auprc']),
                      'delta_vs_untuned': float(metrics['auc']) - ctrl_auc},
                     indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
