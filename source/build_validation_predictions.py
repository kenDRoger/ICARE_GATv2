#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import tempfile
import zipfile
from pathlib import Path

import numpy as np

SOURCE_DIR = Path(__file__).resolve().parent
REPO_ROOT = SOURCE_DIR.parent
LIB_DIR = SOURCE_DIR / "lib"

RESULTS_DIR = REPO_ROOT / "results" / "approach_b_v2"
PREDICTIONS_DIR = RESULTS_DIR / "predictions"
REPORTS_DIR = RESULTS_DIR / "reports"
HPO_DIR = RESULTS_DIR / "hpo"
CONNECTIVITY_DIR = REPO_ROOT / "results" / "connectivity"
SIGNAL_DIR = REPO_ROOT / "data" / "processed_approach_b_v2"

CANONICAL_CV_PLAN = REPO_ROOT / "results" / "reports" / "cv_plan_42.json"
DEFAULT_GAT_REPORT = REPORTS_DIR / "default_gat_eeg_ecg_s42.json"
DEFAULT_GAT_OOF = PREDICTIONS_DIR / "oof_default_gat_eeg_ecg_s42.npz"
DEFAULT_GAT_VAL = PREDICTIONS_DIR / "val_default_gat_eeg_ecg_s42.npz"
RF_TUNED_REPORT = HPO_DIR / "rf_tuned_s42.json"
RF_TUNED_VAL = PREDICTIONS_DIR / "val_rf_tuned_eeg_ecg_s42.npz"

FIXED_SEED = 42
DEFAULT_JOBS = 8
N_FOLDS = 10
EXPECTED_CV_PATIENTS = 215
AUC_TOL = 1e-9
NPZ_KEYS = ("patient_id", "outcome", "prob", "fold")


def _rel(path):
    try:
        return str(Path(path).resolve().relative_to(REPO_ROOT.resolve()))
    except ValueError:
        return str(path)


def _setup_runtime():
    os.environ.update(
        {
            "ICARE_SIGNAL_DIR": str(SIGNAL_DIR),
            "ICARE_SIGNAL_SOURCE": "approach_b_v2",
            "ICARE_RESULTS_DIR": str(RESULTS_DIR),
            "ICARE_CONNECTIVITY_DIR": str(CONNECTIVITY_DIR),
        }
    )
    existing = os.environ.get("PYTHONPATH", "")
    entries = [str(LIB_DIR), str(SOURCE_DIR)]
    if existing:
        entries.extend(part for part in existing.split(os.pathsep) if part)
    ordered = []
    for entry in entries:
        if entry not in ordered:
            ordered.append(entry)
    os.environ["PYTHONPATH"] = os.pathsep.join(ordered)
    for entry in ordered[:2]:
        if entry not in sys.path:
            sys.path.insert(0, entry)


def _canon_pid(value):
    return str(value).strip().zfill(4)


def _load_json(path, label):
    path = Path(path)
    try:
        with path.open(encoding="utf-8") as handle:
            data = json.load(handle)
    except FileNotFoundError as exc:
        raise RuntimeError(f"{label}: missing required file {path}") from exc
    except (OSError, json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise RuntimeError(f"{label}: corrupt or unreadable JSON {path}: {exc}") from exc
    if not isinstance(data, dict):
        raise RuntimeError(f"{label}: expected a JSON object in {path}")
    return data


def _load_canonical_plan():
    data = _load_json(CANONICAL_CV_PLAN, "cv plan")
    raw_folds = data.get("folds")
    if not isinstance(raw_folds, list) or len(raw_folds) != N_FOLDS:
        raise RuntimeError(
            f"cv plan: expected {N_FOLDS} folds in {CANONICAL_CV_PLAN}, "
            f"got {len(raw_folds) if isinstance(raw_folds, list) else type(raw_folds).__name__}"
        )
    try:
        folds = sorted(raw_folds, key=lambda item: int(item["number"]))
    except (KeyError, TypeError, ValueError) as exc:
        raise RuntimeError(f"cv plan: malformed fold entry: {exc}") from exc

    fold_data = {}
    seen_val = set()
    for item in folds:
        if not isinstance(item, dict):
            raise RuntimeError("cv plan: fold entry is not an object")
        try:
            number = int(item["number"])
            train = [_canon_pid(x) for x in item["train"]["patients"]]
            val = [_canon_pid(x) for x in item["val"]["patients"]]
        except (KeyError, TypeError, ValueError) as exc:
            raise RuntimeError(
                f"cv plan: malformed train/val patient list in fold entry: {exc}"
            ) from exc
        if number in fold_data:
            raise RuntimeError(f"cv plan: duplicate fold number {number}")
        if len(val) != len(set(val)):
            raise RuntimeError(f"cv plan: duplicate validation patient in fold {number}")
        if len(train) != len(set(train)):
            raise RuntimeError(f"cv plan: duplicate training patient in fold {number}")
        within_fold_overlap = set(train).intersection(val)
        if within_fold_overlap:
            raise RuntimeError(
                f"cv plan: fold {number} train and validation patients overlap: "
                + ", ".join(sorted(within_fold_overlap)[:5])
            )
        overlap = seen_val.intersection(val)
        if overlap:
            raise RuntimeError(
                "cv plan: overlapping validation patients between folds: "
                + ", ".join(sorted(overlap)[:5])
            )
        seen_val.update(val)
        fold_data[number] = {"train": train, "val": val}

    expected_numbers = set(range(1, N_FOLDS + 1))
    if set(fold_data) != expected_numbers:
        raise RuntimeError(
            f"cv plan: expected fold numbers {sorted(expected_numbers)}, "
            f"got {sorted(fold_data)}"
        )
    if len(seen_val) != EXPECTED_CV_PATIENTS:
        raise RuntimeError(
            f"cv plan: validation union has {len(seen_val)} patients, "
            f"expected {EXPECTED_CV_PATIENTS}"
        )
    fold_of = {
        patient_id: number
        for number, parts in fold_data.items()
        for patient_id in parts["val"]
    }
    return fold_data, fold_of


def _load_npz(path, label, required_keys, exact_keys):
    path = Path(path)
    try:
        with np.load(path, allow_pickle=False) as data:
            names = list(data.files)
            arrays = {name: np.asarray(data[name]) for name in names}
    except FileNotFoundError as exc:
        raise RuntimeError(f"{label}: missing required file {path}") from exc
    except (OSError, ValueError, EOFError, zipfile.BadZipFile) as exc:
        raise RuntimeError(f"{label}: corrupt or unreadable NPZ {path}: {exc}") from exc

    missing = [key for key in required_keys if key not in arrays]
    if missing:
        raise RuntimeError(
            f"{label}: corrupt NPZ {path}: missing keys {missing}; found {sorted(names)}"
        )
    if exact_keys:
        extra = sorted(set(names) - set(required_keys))
        if extra:
            raise RuntimeError(
                f"{label}: corrupt NPZ {path}: unexpected keys {extra}; "
                f"expected exactly {sorted(required_keys)}"
            )
    return arrays


def _canonical_sort_indices(patient_ids, folds):
    pids = np.asarray(patient_ids, dtype=str)
    fold_arr = np.asarray(folds, dtype=np.int64)
    return np.lexsort((pids, fold_arr))


def _validate_canonical_val_arrays(arrays, fold_data, fold_of, label):
    raw_pids = np.asarray(arrays["patient_id"])
    raw_outcome = np.asarray(arrays["outcome"])
    raw_prob = np.asarray(arrays["prob"])
    raw_folds = np.asarray(arrays["fold"])
    pids = raw_pids.astype(str)
    if not np.issubdtype(raw_outcome.dtype, np.integer):
        raise RuntimeError(
            f"{label}: outcome array must have integer dtype, got {raw_outcome.dtype}"
        )
    if not np.issubdtype(raw_folds.dtype, np.integer):
        raise RuntimeError(
            f"{label}: fold array must have integer dtype, got {raw_folds.dtype}"
        )
    if (
        not np.issubdtype(raw_prob.dtype, np.number)
        or np.issubdtype(raw_prob.dtype, np.complexfloating)
    ):
        raise RuntimeError(
            f"{label}: prob array must have real numeric dtype, got {raw_prob.dtype}"
        )
    outcome = raw_outcome.astype(np.int64)
    prob = raw_prob.astype(float)
    folds = raw_folds.astype(np.int64)
    n = len(pids)
    if not (len(outcome) == len(prob) == len(folds) == n):
        raise RuntimeError(
            f"{label}: array length mismatch "
            f"(patient_id={n}, outcome={len(outcome)}, prob={len(prob)}, fold={len(folds)})"
        )
    if n != EXPECTED_CV_PATIENTS:
        raise RuntimeError(
            f"{label}: has {n} patients, expected {EXPECTED_CV_PATIENTS}"
        )
    if len(set(pids.tolist())) != n:
        raise RuntimeError(f"{label}: duplicate patient_id values")
    expected_ids = set(fold_of)
    actual_ids = set(pids.tolist())
    if actual_ids != expected_ids:
        missing = sorted(expected_ids - actual_ids)
        extra = sorted(actual_ids - expected_ids)
        raise RuntimeError(
            f"{label}: patient IDs do not exactly match the CV plan validation union "
            f"(missing={missing[:5]}, extra={extra[:5]})"
        )
    for patient_id, fold_number in zip(pids.tolist(), folds.tolist()):
        expected_fold = fold_of[patient_id]
        if int(fold_number) != expected_fold:
            raise RuntimeError(
                f"{label}: patient {patient_id} assigned to fold {fold_number}, "
                f"canonical plan puts it in fold {expected_fold}"
            )
    if not np.all(np.isin(outcome, [0, 1])):
        raise RuntimeError(f"{label}: outcome must contain only 0/1 labels")
    if not np.all(np.isfinite(prob)):
        raise RuntimeError(f"{label}: prob contains non-finite values")
    if not np.all((prob >= 0.0) & (prob <= 1.0)):
        raise RuntimeError(f"{label}: prob values must all be within [0, 1]")
    order = _canonical_sort_indices(pids, folds)
    if not np.array_equal(order, np.arange(n)):
        raise RuntimeError(
            f"{label}: rows are not canonically sorted by fold then patient_id"
        )
    if set(fold_data) != set(range(1, N_FOLDS + 1)):
        raise RuntimeError(f"{label}: canonical fold map changed unexpectedly")
    return pids, outcome, prob, folds


def _compute_aucs(pids, outcome, prob, fold_data, compute_metrics, label):
    pids = np.asarray(pids, dtype=str)
    outcome = np.asarray(outcome, dtype=int)
    prob = np.asarray(prob, dtype=float)
    fold_aucs = {}
    for number in sorted(fold_data):
        mask = np.isin(pids, np.asarray(fold_data[number]["val"], dtype=str))
        expected_n = len(fold_data[number]["val"])
        if int(mask.sum()) != expected_n:
            raise RuntimeError(
                f"{label}: fold {number} has {int(mask.sum())} rows, "
                f"expected {expected_n}"
            )
        auc = float(compute_metrics(outcome[mask], prob[mask])["auc"])
        fold_aucs[number] = auc
    overall = float(compute_metrics(outcome, prob)["auc"])
    return fold_aucs, overall


def _require_auc_close(label, got, expected, tol=AUC_TOL):
    if not (math.isfinite(got) and math.isfinite(expected)):
        raise RuntimeError(
            f"{label}: non-finite AUC (got={got!r}, expected={expected!r})"
        )
    if abs(got - expected) > tol:
        raise RuntimeError(
            f"{label}: AUC mismatch (got={got:.12f}, expected={expected:.12f}, "
            f"diff={abs(got - expected):.3g}, tol={tol:g})"
        )


def _parse_gat_report(report, fold_data):
    raw_folds = report.get("folds")
    if not isinstance(raw_folds, list) or len(raw_folds) != len(fold_data):
        raise RuntimeError(
            f"default GAT report: expected {len(fold_data)} folds, "
            f"got {len(raw_folds) if isinstance(raw_folds, list) else type(raw_folds).__name__}"
        )
    expected_fold_aucs = {}
    for entry in raw_folds:
        if not isinstance(entry, dict):
            raise RuntimeError("default GAT report: fold entry is not an object")
        try:
            number = int(entry["fold"])
            auc = float(entry["best_validation_auc"])
        except (KeyError, TypeError, ValueError) as exc:
            raise RuntimeError(
                f"default GAT report: malformed fold metric entry: {exc}"
            ) from exc
        if number in expected_fold_aucs:
            raise RuntimeError(f"default GAT report: duplicate fold {number}")
        expected_fold_aucs[number] = auc
    if set(expected_fold_aucs) != set(fold_data):
        raise RuntimeError(
            "default GAT report: fold numbers do not match canonical plan "
            f"({sorted(expected_fold_aucs)} vs {sorted(fold_data)})"
        )
    try:
        expected_oof = float(report["oof_metrics"]["auc"])
    except (KeyError, TypeError, ValueError) as exc:
        raise RuntimeError(
            f"default GAT report: missing or malformed oof_metrics.auc: {exc}"
        ) from exc
    return expected_fold_aucs, expected_oof


def _load_rf_n_trials():
    report = _load_json(RF_TUNED_REPORT, "tuned RF report")
    try:
        n_trials = int(report["n_trials"])
    except (KeyError, TypeError, ValueError) as exc:
        raise RuntimeError(f"tuned RF report: malformed n_trials: {exc}") from exc
    if n_trials <= 0:
        raise RuntimeError(f"tuned RF report: invalid n_trials {n_trials}")
    return n_trials


def _check_rf_trial_range(trial_number, n_trials):
    if trial_number < 0 or trial_number >= n_trials:
        raise RuntimeError(
            f"--rf-trial-number {trial_number} is outside the "
            f"trial range 0..{n_trials - 1}"
        )


def _parse_rf_report(report, fold_data, seed):
    try:
        report_seed = int(report["seed"])
        n_trials = int(report["n_trials"])
    except (KeyError, TypeError, ValueError) as exc:
        raise RuntimeError(f"tuned RF report: malformed seed/n_trials: {exc}") from exc
    if report_seed != int(seed):
        raise RuntimeError(
            f"tuned RF report: seed {report_seed} does not match requested seed {seed}"
        )
    if n_trials <= 0:
        raise RuntimeError(f"tuned RF report: invalid n_trials {n_trials}")
    params = report.get("best_params")
    if not isinstance(params, dict) or not params:
        raise RuntimeError("tuned RF report: best_params must be a non-empty object")
    raw_aucs = report.get("fold_aucs")
    if not isinstance(raw_aucs, dict):
        raise RuntimeError("tuned RF report: fold_aucs must be an object")
    fold_aucs = {}
    for key, value in raw_aucs.items():
        try:
            number = int(key)
            auc = float(value)
        except (TypeError, ValueError) as exc:
            raise RuntimeError(
                f"tuned RF report: malformed fold_aucs entry {key!r}: {exc}"
            ) from exc
        if number in fold_aucs:
            raise RuntimeError(f"tuned RF report: duplicate fold_aucs key {key!r}")
        fold_aucs[number] = auc
    if set(fold_aucs) != set(fold_data):
        raise RuntimeError(
            "tuned RF report: fold_aucs keys do not match canonical plan "
            f"({sorted(fold_aucs)} vs {sorted(fold_data)})"
        )
    if not all(math.isfinite(value) for value in fold_aucs.values()):
        raise RuntimeError("tuned RF report: fold_aucs contains non-finite values")
    return fold_aucs, dict(params), n_trials


def _verify_fold_aucs(label, got_aucs, expected_aucs):
    if set(got_aucs) != set(expected_aucs):
        raise RuntimeError(
            f"{label}: fold set mismatch ({sorted(got_aucs)} vs {sorted(expected_aucs)})"
        )
    for number in sorted(expected_aucs):
        _require_auc_close(
            f"{label} fold {number}",
            float(got_aucs[number]),
            float(expected_aucs[number]),
        )


def _derive_gat_arrays(oof_arrays, fold_data, fold_of):
    pids = np.asarray(oof_arrays["patient_id"]).astype(str)
    outcome = np.asarray(oof_arrays["outcome"]).astype(np.int64)
    prob = np.asarray(oof_arrays["prob"]).astype(float)
    n = len(pids)
    if not (len(outcome) == len(prob) == n):
        raise RuntimeError(
            "default GAT OOF: array length mismatch "
            f"(patient_id={n}, outcome={len(outcome)}, prob={len(prob)})"
        )
    if len(set(pids.tolist())) != n:
        raise RuntimeError("default GAT OOF: duplicate patient_id values")
    expected_ids = set(fold_of)
    actual_ids = set(pids.tolist())
    if actual_ids != expected_ids:
        missing = sorted(expected_ids - actual_ids)
        extra = sorted(actual_ids - expected_ids)
        raise RuntimeError(
            "default GAT OOF: patient IDs do not exactly match the CV plan "
            f"validation union (missing={missing[:5]}, extra={extra[:5]})"
        )
    folds = np.asarray([fold_of[p] for p in pids.tolist()], dtype=np.int64)
    order = _canonical_sort_indices(pids, folds)
    arrays = {
        "patient_id": pids[order],
        "outcome": outcome[order],
        "prob": prob[order],
        "fold": folds[order],
    }
    return _validate_canonical_val_arrays(
        arrays, fold_data, fold_of, "derived default GAT val artifact"
    )


def _write_npz_atomic(path, patient_id, outcome, prob, fold):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(
        dir=str(path.parent), prefix=path.name + ".", suffix=".tmp.npz"
    )
    try:
        with os.fdopen(fd, "wb") as handle:
            np.savez_compressed(
                handle,
                patient_id=np.asarray(patient_id, dtype=str),
                outcome=np.asarray(outcome, dtype=np.int64),
                prob=np.asarray(prob, dtype=np.float64),
                fold=np.asarray(fold, dtype=np.int64),
            )
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def _run_default_gat(args):
    _setup_runtime()
    from utils import compute_metrics

    fold_data, fold_of = _load_canonical_plan()
    report = _load_json(DEFAULT_GAT_REPORT, "default GAT report")
    expected_fold_aucs, expected_oof_auc = _parse_gat_report(report, fold_data)
    oof_arrays = _load_npz(
        DEFAULT_GAT_OOF,
        "default GAT OOF",
        required_keys=("patient_id", "outcome", "prob"),
        exact_keys=False,
    )
    pids, outcome, prob, folds = _derive_gat_arrays(oof_arrays, fold_data, fold_of)
    fold_aucs, overall_auc = _compute_aucs(
        pids, outcome, prob, fold_data, compute_metrics, "default GAT OOF"
    )
    _verify_fold_aucs("default GAT OOF", fold_aucs, expected_fold_aucs)
    _require_auc_close(
        "default GAT OOF overall", overall_auc, expected_oof_auc
    )

    if DEFAULT_GAT_VAL.exists():
        existing = _load_npz(
            DEFAULT_GAT_VAL,
            "default GAT val artifact",
            required_keys=NPZ_KEYS,
            exact_keys=True,
        )
        ex_pids, ex_outcome, ex_prob, ex_folds = _validate_canonical_val_arrays(
            existing, fold_data, fold_of, "default GAT val artifact"
        )
        if not (
            np.array_equal(ex_pids, pids)
            and np.array_equal(ex_outcome, outcome)
            and np.array_equal(ex_prob, prob)
            and np.array_equal(ex_folds, folds)
        ):
            raise RuntimeError(
                "default GAT val artifact does not match the derived OOF/plan data; "
                f"refusing corrupt or mismatched existing output {DEFAULT_GAT_VAL}"
            )
        ex_aucs, ex_overall = _compute_aucs(
            ex_pids,
            ex_outcome,
            ex_prob,
            fold_data,
            compute_metrics,
            "default GAT val artifact",
        )
        _verify_fold_aucs(
            "default GAT val artifact", ex_aucs, expected_fold_aucs
        )
        _require_auc_close(
            "default GAT val artifact overall", ex_overall, expected_oof_auc
        )
        if not args.force:
            print(
                "default GAT validation predictions: reusing valid existing artifact "
                f"{_rel(DEFAULT_GAT_VAL)} (use --force to rebuild)"
            )
            return
        print(
            "default GAT validation predictions: rebuilding valid existing artifact "
            f"because --force was supplied"
        )

    _write_npz_atomic(DEFAULT_GAT_VAL, pids, outcome, prob, folds)
    print(
        "default GAT validation predictions: validated 10 folds and 215 patients "
        f"(OOF AUC={overall_auc:.6f}); wrote {_rel(DEFAULT_GAT_VAL)}"
    )


def _validate_loaded_plan(plan, fold_data):
    loaded_folds = sorted(plan.folds, key=lambda fold: int(fold.number))
    loaded_numbers = [int(fold.number) for fold in loaded_folds]
    if loaded_numbers != sorted(fold_data):
        raise RuntimeError(
            "tuned RF design plan fold numbers do not match canonical cv plan "
            f"({loaded_numbers} vs {sorted(fold_data)})"
        )
    for fold in loaded_folds:
        number = int(fold.number)
        canonical = fold_data[number]
        loaded_train = sorted(_canon_pid(x) for x in np.asarray(fold.train).tolist())
        loaded_val = sorted(_canon_pid(x) for x in np.asarray(fold.val).tolist())
        if loaded_train != sorted(canonical["train"]):
            raise RuntimeError(
                f"tuned RF design plan fold {number} train patients do not match "
                f"{_rel(CANONICAL_CV_PLAN)}"
            )
        if loaded_val != sorted(canonical["val"]):
            raise RuntimeError(
                f"tuned RF design plan fold {number} val patients do not match "
                f"{_rel(CANONICAL_CV_PLAN)}"
            )
    canonical_pool = {
        patient_id
        for parts in fold_data.values()
        for patient_id in parts["val"]
    }
    loaded_pool = {_canon_pid(x) for x in np.asarray(plan.cv_pool_patients).tolist()}
    if loaded_pool != canonical_pool:
        raise RuntimeError(
            "tuned RF design plan CV pool does not match canonical cv plan"
        )


def _evaluate_rf_trial(rf_tuning, X, y, folds, params, seed, trial_number, jobs):
    import pandas as pd
    from utils import patient_level_probs

    results = {}
    for fold in folds:
        random_state = rf_tuning.trial_seed(seed, fold.number, trial_number)
        model = rf_tuning.TunedRf(
            **params, random_state=int(random_state), n_jobs=int(jobs)
        )
        model.fit(X[fold.train], y[fold.train])
        clip_probs = np.asarray(
            model.predict_proba(X[fold.val]), dtype=float
        )
        auc = float(rf_tuning.fold_auc(y, fold, clip_probs))
        clip_df = pd.DataFrame(
            {
                "patient_id": np.asarray(fold.val_groups).astype(str),
                "outcome": np.asarray(y)[fold.val].astype(int),
            }
        )
        pids, labels, probs = patient_level_probs(clip_df, clip_probs)
        results[int(fold.number)] = {
            "patient_id": np.asarray(pids).astype(str),
            "outcome": np.asarray(labels).astype(np.int64),
            "prob": np.asarray(probs, dtype=float),
            "fold": np.full(len(pids), int(fold.number), dtype=np.int64),
            "auc": auc,
        }
    return results


def _verify_rf_results(results, stored_aucs, label):
    for number in sorted(stored_aucs):
        if number not in results:
            raise RuntimeError(f"{label}: missing result for fold {number}")
        _require_auc_close(
            f"{label} fold {number}",
            float(results[number]["auc"]),
            float(stored_aucs[number]),
        )


def _assemble_rf_results(results, fold_data, fold_of):
    chunks = []
    for number in sorted(fold_data):
        if number not in results:
            raise RuntimeError(
                f"tuned RF validation predictions: missing fold {number} results"
            )
        entry = results[number]
        pids = np.asarray(entry["patient_id"]).astype(str)
        expected = sorted(fold_data[number]["val"])
        if sorted(pids.tolist()) != expected:
            raise RuntimeError(
                f"tuned RF validation predictions: fold {number} patient set "
                "does not match canonical plan validation patients"
            )
        chunks.append(
            (
                pids,
                np.asarray(entry["outcome"]).astype(np.int64),
                np.asarray(entry["prob"], dtype=float),
                np.asarray(entry["fold"]).astype(np.int64),
            )
        )
    pids = np.concatenate([chunk[0] for chunk in chunks])
    outcome = np.concatenate([chunk[1] for chunk in chunks])
    prob = np.concatenate([chunk[2] for chunk in chunks])
    folds = np.concatenate([chunk[3] for chunk in chunks])
    order = _canonical_sort_indices(pids, folds)
    arrays = {
        "patient_id": pids[order],
        "outcome": outcome[order],
        "prob": prob[order],
        "fold": folds[order],
    }
    return _validate_canonical_val_arrays(
        arrays, fold_data, fold_of, "derived tuned RF val artifact"
    )


def _run_tuned_rf(args):
    _setup_runtime()
    from utils import compute_metrics

    fold_data, fold_of = _load_canonical_plan()
    rf_report = _load_json(RF_TUNED_REPORT, "tuned RF report")
    stored_fold_aucs, best_params, n_trials = _parse_rf_report(
        rf_report, fold_data, args.seed
    )
    _check_rf_trial_range(args.rf_trial_number, n_trials)

    if RF_TUNED_VAL.exists():
        existing = _load_npz(
            RF_TUNED_VAL,
            "tuned RF val artifact",
            required_keys=NPZ_KEYS,
            exact_keys=True,
        )
        ex_pids, ex_outcome, ex_prob, ex_folds = _validate_canonical_val_arrays(
            existing, fold_data, fold_of, "tuned RF val artifact"
        )
        ex_aucs, _ = _compute_aucs(
            ex_pids,
            ex_outcome,
            ex_prob,
            fold_data,
            compute_metrics,
            "tuned RF val artifact",
        )
        _verify_fold_aucs(
            "tuned RF val artifact", ex_aucs, stored_fold_aucs
        )
        if not args.force:
            print(
                "tuned RF validation predictions: reusing valid existing artifact "
                f"{_rel(RF_TUNED_VAL)} (use --force to rebuild)"
            )
            return
        print(
            "tuned RF validation predictions: rebuilding valid existing artifact "
            "because --force was supplied"
        )

    import rf_tuned
    from models import rf_tuning

    X, y, plan, nfm = rf_tuned.load_design(modality="eeg_ecg", late_window=True)
    _validate_loaded_plan(plan, fold_data)
    folds = rf_tuning.plan_folds(plan, nfm)
    if [int(fold.number) for fold in folds] != sorted(fold_data):
        raise RuntimeError(
            "tuned RF plan_folds: fold numbers do not match canonical plan "
            f"({[int(fold.number) for fold in folds]} vs {sorted(fold_data)})"
        )

    trial_number = int(args.rf_trial_number)
    print(
        "tuned RF: using trial number %d (default 42 is the Optuna best-trial "
        "number that reproduces the stored report's fold AUCs; "
        "--rf-trial-number overrides)" % trial_number,
        flush=True,
    )
    results = _evaluate_rf_trial(
        rf_tuning, X, y, folds, best_params, args.seed, trial_number, args.jobs
    )
    _verify_rf_results(
        results,
        stored_fold_aucs,
        f"tuned RF trial {trial_number}",
    )

    pids, outcome, prob, fold_ids = _assemble_rf_results(
        results, fold_data, fold_of
    )
    out_aucs, _ = _compute_aucs(
        pids,
        outcome,
        prob,
        fold_data,
        compute_metrics,
        "derived tuned RF val artifact",
    )
    _verify_fold_aucs(
        "derived tuned RF val artifact", out_aucs, stored_fold_aucs
    )
    _write_npz_atomic(RF_TUNED_VAL, pids, outcome, prob, fold_ids)
    print(
        "tuned RF validation predictions: validated 10 folds and 215 patients "
        f"with matching trial {trial_number}; wrote {_rel(RF_TUNED_VAL)}"
    )


def _print_dry_plan(args):
    n_trials = _load_rf_n_trials()
    _check_rf_trial_range(args.rf_trial_number, n_trials)
    trial_text = (
        f"use trial number {args.rf_trial_number} (valid range 0..{n_trials - 1}; "
        "default 42 is the Optuna best-trial number that reproduces the stored "
        "report's fold AUCs; --rf-trial-number overrides; all 10 fold AUCs still "
        "verified against stored JSON)"
    )
    print("[DRY-RUN] build_validation_predictions Approach-B v2")
    print(f"  seed: {args.seed} (fixed B2 seed)")
    print(f"  jobs: {args.jobs}")
    print(f"  device: {args.device} (accepted no-op)")
    print(f"  force: {bool(args.force)}")
    print("  mode: reuse valid existing NPZ unless --force; refuse corrupt/mismatch")
    print("  default GAT validation predictions:")
    print(f"    output : {_rel(DEFAULT_GAT_VAL)}")
    print(f"    oof    : {_rel(DEFAULT_GAT_OOF)}")
    print(f"    plan   : {_rel(CANONICAL_CV_PLAN)}")
    print(f"    report : {_rel(DEFAULT_GAT_REPORT)}")
    print(
        "    checks : assign fold from plan validation patient lists; 215 IDs "
        "exactly match union with no duplicates/overlap; canonical sort by "
        "fold then patient_id; per-fold and overall OOF AUC match report "
        f"within {AUC_TOL:g}; write only patient_id/outcome/prob/fold atomically"
    )
    print(
        "    existing output: "
        + ("present (validate then reuse/rebuild)" if DEFAULT_GAT_VAL.exists() else "absent (derive)")
    )
    print("  tuned RF validation predictions:")
    print(f"    output : {_rel(RF_TUNED_VAL)}")
    print(f"    report : {_rel(RF_TUNED_REPORT)}")
    print(
        "    design : source/lib/rf_tuned.py load_design(modality='eeg_ecg', "
        "late_window=True) using frozen report best_params"
    )
    print(
        "    folds  : source/lib/models/rf_tuning.py plan_folds over canonical "
        "plan; fit train clips, predict val clips, patient-level mean probs"
    )
    print(
        "    seed   : random_state per fold = seed + 1000*fold_number + trial_number"
    )
    print(f"    trial  : {trial_text}")
    print(
        "    checks : all 10 fold AUCs match stored rf_tuned_s42.json fold_aucs "
        f"within {AUC_TOL:g}; 215 CV-pool IDs; canonical sort; atomic NPZ keys "
        "patient_id/outcome/prob/fold"
    )
    print(
        "    existing output: "
        + ("present (validate arrays/fold AUCs then reuse/rebuild)" if RF_TUNED_VAL.exists() else "absent (derive)")
    )
    print("  dry-run: no features loaded, no models fitted, no files written.")


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=(
            "Build the Approach-B v2 validation-prediction NPZ artifacts for "
            "default GAT and tuned RF (no-argument B2 defaults)."
        )
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="print the plan/checks without loading features, fitting or writing",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="rebuild valid existing target NPZ artifacts",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=FIXED_SEED,
        help="Approach-B v2 fixed seed (must be 42)",
    )
    parser.add_argument(
        "--device",
        default="auto",
        help="accepted for CLI compatibility; no-op",
    )
    parser.add_argument(
        "--rf-trial-number",
        type=int,
        default=42,
        help=(
            "RF trial number used for the per-fold random_state "
            "(default: 42, the Optuna best-trial number that reproduces the "
            "stored report's fold AUCs); all 10 fold AUCs are still verified "
            "against the stored report"
        ),
    )
    parser.add_argument(
        "--jobs",
        type=int,
        default=DEFAULT_JOBS,
        help=f"RF n_jobs value (default: {DEFAULT_JOBS})",
    )
    args = parser.parse_args(argv)

    if args.seed != FIXED_SEED:
        print(
            "build_validation_predictions: --seed must be 42 because Approach-B "
            f"v2 artifact names are fixed; got {args.seed}",
            file=sys.stderr,
        )
        return 2
    if args.jobs < 1:
        print(
            f"build_validation_predictions: --jobs must be >= 1; got {args.jobs}",
            file=sys.stderr,
        )
        return 2
    if args.rf_trial_number < 0:
        print(
            "build_validation_predictions: --rf-trial-number must be >= 0; "
            f"got {args.rf_trial_number}",
            file=sys.stderr,
        )
        return 2

    if args.dry_run:
        try:
            _print_dry_plan(args)
        except (RuntimeError, OSError, ValueError, KeyError, TypeError) as exc:
            print(f"build_validation_predictions: {exc}", file=sys.stderr)
            return 1
        return 0

    try:
        _run_default_gat(args)
        _run_tuned_rf(args)
    except (RuntimeError, OSError, ValueError, KeyError, TypeError) as exc:
        print(f"build_validation_predictions: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
