"""5x5 repeated stratified CV for the Random Forest baseline.

The GAT arms carry this stability result; the Random Forest does not, which makes
the stability evidence asymmetric across models. This runner closes that gap by
reusing the project's own RF helpers, so the estimator is the same one behind the
10-fold and holdout figures.

Run: .venv/bin/python source/lib/run_repeated_cv_rf.py --seed 42
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

SRC = Path(__file__).resolve().parent
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import features.parquet_loader as pl  # noqa: E402
import repeated_cv  # noqa: E402
from paths import REPORTS_DIR, ensure_dirs  # noqa: E402
from run_experiments import (  # noqa: E402
    _build_nfm,
    _rf_design,
    _rf_metrics_for,
    build_plan,
    load_patient_outcomes,
)

log = logging.getLogger("repeated_cv_rf")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--late-window", action="store_true", default=True)
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                        datefmt="%H:%M:%S", stream=sys.stdout, force=True)
    ensure_dirs()

    md = load_patient_outcomes()
    plan = build_plan(md, n_splits=10)
    sub = pl.load_features(strict=False, reference_patients=plan.cv_pool_patients)
    sub = sub[sub["Patient_ID"].isin(np.concatenate([plan.test_patients,
                                                     plan.cv_pool_patients]))]
    nfm = _build_nfm(sub, "eeg_ecg", SimpleNamespace(late_window=True))
    X, y = _rf_design(nfm)

    rep = repeated_cv.build_repeated_plan(
        md["patient_id"], md["outcome_label"], n_repeats=5, n_splits=5,
        seed=int(args.seed))
    log.info("RF repeated CV: %d patients, %d folds", len(rep.patients), len(rep.folds))

    fold_aucs = []
    for n, fold in enumerate(rep.folds):
        tr = np.flatnonzero(np.isin(nfm.patient_ids, np.asarray(fold.train)))
        va = np.flatnonzero(np.isin(nfm.patient_ids, np.asarray(fold.val)))
        metrics, *_ = _rf_metrics_for(X, y, nfm, tr, va, int(args.seed))
        fold_aucs.append(float(metrics.get("auc")))
        log.info("repeat %d fold %d val AUC %.4f", fold.repeat, fold.number,
                 fold_aucs[-1])

    agg = repeated_cv.aggregate_auc(rep, fold_aucs)
    payload = {
        "model": "rf",
        "modality": "eeg_ecg",
        "seed": int(args.seed),
        "n_repeats": rep.n_repeats,
        "n_splits": rep.n_splits,
        "n_folds": agg["n_folds"],
        "n_patients": int(len(rep.patients)),
        "mean_auc": agg["mean_auc"],
        "sd_across_repeats": agg["sd_across_repeats"],
        "sd_across_folds": agg["sd_across_folds"],
        "repeat_means": agg["repeat_means"],
        "fold_aucs": fold_aucs,
        "selection": "none (untuned baseline, fixed configuration)",
        "note": ("stability result reported alongside the 10-fold CV and the "
                 "holdout; never a replacement"),
    }
    out = REPORTS_DIR / f"repeated_cv_rf_s{args.seed}.json"
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    log.info("written: %s  mean AUC %.4f (SD repeats %.4f, folds %.4f)",
             out.name, payload["mean_auc"], payload["sd_across_repeats"],
             payload["sd_across_folds"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
