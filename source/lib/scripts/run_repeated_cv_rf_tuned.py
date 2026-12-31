"""5x5 repeated stratified CV for the tuned Random Forest arm (S2/S3).

Reuses the repeated-CV splitter and the project's RF feature/design helpers,
but instantiates ``TunedRf`` with the hyperparameters recorded in
``results/hpo/rf_tuned_s42.json`` (the tuned forest arm). Aborts if that report
or any tuned parameter is missing; never falls back to the untuned defaults.

Writes ``results/reports/repeated_cv_rf_tuned_s42.json`` and the 25 per-fold
histories ``results/reports/repeated_cv_rf_tuned_fold<n>_history_s42.json``.

Run: .venv/bin/python scripts/run_repeated_cv_rf_tuned.py --seed 42
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

LIB = Path(__file__).resolve().parents[1]
if str(LIB) not in sys.path:
    sys.path.insert(0, str(LIB))

import features.parquet_loader as pl  # noqa: E402
import repeated_cv  # noqa: E402
from models.rf_tuning import TunedRf  # noqa: E402
from paths import HPO_DIR, REPORTS_DIR, ensure_dirs  # noqa: E402
from run_experiments import (  # noqa: E402
    _build_nfm,
    _patient_metrics,
    _rf_design,
    load_patient_outcomes,
)

log = logging.getLogger("repeated_cv_rf_tuned")

REQUIRED_PARAMS = ("n_estimators", "max_depth", "min_samples_leaf",
                   "min_samples_split", "max_features")


def tuned_report_path(seed: int) -> Path:
    return Path(HPO_DIR) / f"rf_tuned_s{int(seed)}.json"


def load_tuned_params(path: Path) -> dict:
    path = Path(path)
    if not path.exists():
        raise SystemExit(
            f"tuned RF report not found: {path}\n"
            "run source/lib/rf_tuned.py first — the tuned arm must not fall back to "
            "the untuned defaults"
        )
    payload = json.loads(path.read_text(encoding="utf-8"))
    params = payload.get("best_params") or {}
    missing = [k for k in REQUIRED_PARAMS if k not in params]
    if missing:
        raise SystemExit(
            f"{path} carries no best_params for {missing} (has {sorted(params)})"
        )
    return {k: params[k] for k in REQUIRED_PARAMS}


def _fitted_params(clf: TunedRf) -> dict:
    got = clf.clf.get_params()
    return {k: got[k] for k in REQUIRED_PARAMS}


def assert_fitted_params(clf: TunedRf, params: dict) -> None:
    fitted = _fitted_params(clf)
    if fitted != params:
        raise AssertionError(
            "fitted RF parameters do not match the tuned report: "
            f"fitted={fitted} report={params}"
        )


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--late-window", action="store_true", default=True)
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                        datefmt="%H:%M:%S", stream=sys.stdout, force=True)
    ensure_dirs()

    seed = int(args.seed)
    report_path = tuned_report_path(seed)
    params = load_tuned_params(report_path)
    log.info("tuned RF params from %s: %s", report_path, params)

    md = load_patient_outcomes()
    rep = repeated_cv.build_repeated_plan(
        md["patient_id"], md["outcome_label"], n_repeats=5, n_splits=5,
        seed=seed)
    assert len(rep.patients) == 269, len(rep.patients)
    assert rep.n_repeats == 5, rep.n_repeats
    assert rep.n_splits == 5, rep.n_splits
    assert len(rep.folds) == 25, len(rep.folds)
    assert seed == 42 and rep.seed == 42, (seed, rep.seed)
    assert len(rep.repeats) == 5
    assert all(len(r.folds) == 5 for r in rep.repeats)

    sub = pl.load_features(strict=False, reference_patients=rep.patients)
    sub = sub[sub["Patient_ID"].isin(rep.patients)]
    nfm = _build_nfm(sub, "eeg_ecg", SimpleNamespace(late_window=True))
    X, y = _rf_design(nfm)
    log.info("RF tuned repeated CV: %d patients, %d folds",
             len(rep.patients), len(rep.folds))

    fold_aucs = []
    for n, fold in enumerate(rep.folds):
        tr = np.flatnonzero(np.isin(nfm.patient_ids, np.asarray(fold.train)))
        va = np.flatnonzero(np.isin(nfm.patient_ids, np.asarray(fold.val)))
        clf = TunedRf(**params, random_state=seed)
        clf.fit(X[tr], y[tr])
        if n == 0:
            assert_fitted_params(clf, params)
        probs = clf.predict_proba(X[va])
        metrics, _pids, _labels, _probs = _patient_metrics(nfm, va, probs)
        auc = float(metrics.get("auc"))
        fold_aucs.append(auc)
        history = {
            "model": "rf_tuned",
            "modality": "eeg_ecg",
            "seed": seed,
            "fold_index": n,
            "repeat": fold.repeat,
            "fold": fold.number,
            "repeat_seed": fold.seed,
            "n_train": int(len(tr)),
            "n_val": int(len(va)),
            "auc": auc,
            "params": params,
            "history": [{
                "fold_index": n,
                "repeat": fold.repeat,
                "fold": fold.number,
                "n_train": int(len(tr)),
                "n_val": int(len(va)),
                "auc": auc,
            }],
        }
        hpath = REPORTS_DIR / (
            f"repeated_cv_rf_tuned_fold{n}_history_s{seed}.json")
        hpath.write_text(json.dumps(history, indent=2), encoding="utf-8")
        log.info("repeat %d fold %d val AUC %.4f", fold.repeat, fold.number, auc)

    agg = repeated_cv.aggregate_auc(rep, fold_aucs)
    assert agg["n_folds"] == 25, agg["n_folds"]
    payload = {
        "model": "rf_tuned",
        "modality": "eeg_ecg",
        "seed": seed,
        "n_repeats": rep.n_repeats,
        "n_splits": rep.n_splits,
        "n_folds": agg["n_folds"],
        "n_patients": int(len(rep.patients)),
        "mean_auc": agg["mean_auc"],
        "sd_across_repeats": agg["sd_across_repeats"],
        "sd_across_folds": agg["sd_across_folds"],
        "repeat_means": agg["repeat_means"],
        "fold_aucs": fold_aucs,
        "selection": (
            f"tuned configuration from {report_path.name}: "
            + json.dumps(params, sort_keys=True)
        ),
        "note": ("stability result reported alongside the 10-fold CV and the "
                 "holdout; never a replacement"),
    }
    out = REPORTS_DIR / f"repeated_cv_rf_tuned_s{seed}.json"
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    log.info("written: %s  mean AUC %.4f (SD repeats %.4f, folds %.4f)",
             out.name, payload["mean_auc"], payload["sd_across_repeats"],
             payload["sd_across_folds"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
