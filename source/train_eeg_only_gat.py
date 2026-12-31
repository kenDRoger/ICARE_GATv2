#!/usr/bin/env python3
from __future__ import annotations

import json
import math
import sys
import zipfile
from pathlib import Path

SOURCE_DIR = Path(__file__).resolve().parent
SOURCE_LIB = SOURCE_DIR / "lib"
if str(SOURCE_LIB) not in sys.path:
    sys.path.insert(0, str(SOURCE_LIB))

from source_runner import (  # noqa: E402
    make_parser,
    print_dry_plan,
    setup_source_runtime,
    skip_if_valid,
)

MODALITY = "eeg"


def _load_prerequisite(path, cfg, seed):
    if not path.is_file():
        raise RuntimeError(
            "train_eeg_only_gat: missing prerequisite tuned multimodal GAT "
            f"config {path}; run the multimodal GAT training first"
        )
    try:
        with path.open(encoding="utf-8") as fh:
            report = json.load(fh)
    except (json.JSONDecodeError, UnicodeDecodeError, OSError) as exc:
        raise RuntimeError(
            f"train_eeg_only_gat: corrupt prerequisite config {path}: {exc}"
        ) from exc
    if not isinstance(report, dict):
        raise RuntimeError(
            f"train_eeg_only_gat: corrupt prerequisite config {path}: "
            "expected JSON object"
        )
    _check_fields(
        report,
        path,
        "prerequisite config",
        {
            "model": cfg.PRIMARY_MODEL,
            "modality": cfg.PRIMARY_MODALITY,
            "seed": int(seed),
            "n_folds": int(cfg.N_FOLDS),
        },
    )
    best_params = report.get("best_params")
    if not isinstance(best_params, dict) or not best_params:
        raise RuntimeError(
            f"train_eeg_only_gat: mismatched prerequisite config {path}: "
            "missing best_params"
        )
    folds = report.get("folds")
    expected_folds = {str(k) for k in range(1, int(cfg.N_FOLDS) + 1)}
    if not isinstance(folds, dict) or set(folds) != expected_folds:
        raise RuntimeError(
            f"train_eeg_only_gat: mismatched prerequisite config {path}: "
            f"expected {cfg.N_FOLDS} fold entries"
        )
    if not _is_finite_number(report.get("mean_auc")):
        raise RuntimeError(
            f"train_eeg_only_gat: corrupt prerequisite config {path}: "
            "missing finite mean_auc"
        )
    return best_params


def _is_finite_number(value):
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def _is_int(value):
    return isinstance(value, int) and not isinstance(value, bool)


def _load_json_object(path, description):
    if not path.is_file():
        raise RuntimeError(f"train_eeg_only_gat: missing {description}: {path}")
    try:
        with path.open(encoding="utf-8") as fh:
            payload = json.load(fh)
    except (json.JSONDecodeError, UnicodeDecodeError, OSError) as exc:
        raise RuntimeError(
            f"train_eeg_only_gat: corrupt {description} {path}: {exc}"
        ) from exc
    if not isinstance(payload, dict):
        raise RuntimeError(
            f"train_eeg_only_gat: corrupt {description} {path}: expected JSON object"
        )
    return payload


def _check_fields(payload, path, description, expected):
    for key, value in expected.items():
        if payload.get(key) != value:
            raise RuntimeError(
                f"train_eeg_only_gat: mismatched {description} {path}: "
                f"{key}={payload.get(key)!r}, expected {value!r}"
            )


def _expected_artifacts(cfg, seed):
    paths = cfg.artifact_paths(seed)
    return {
        "cv_report": paths["cv_gat_eeg"],
        "val_predictions": paths["val_gat_eeg_npz"],
        "holdout_predictions": paths["holdout_gat_eeg_npz"],
        "holdout_report": paths["holdout_gat_eeg_report"],
        "final_model": cfg.MODELS_DIR / f"gat_eeg_final_s{int(seed)}.pt",
    }


def _validate_cv_report(path, cfg, seed):
    report = _load_json_object(path, "CV report")
    _check_fields(
        report,
        path,
        "CV report",
        {
            "model": cfg.PRIMARY_MODEL,
            "modality": MODALITY,
            "seed": int(seed),
            "n_folds": int(cfg.N_FOLDS),
        },
    )
    for key in ("mean_auc", "std_auc"):
        if not _is_finite_number(report.get(key)):
            raise RuntimeError(
                f"train_eeg_only_gat: corrupt CV report {path}: missing finite {key}"
            )
    mean_auc = float(report["mean_auc"])
    if not 0.0 <= mean_auc <= 1.0:
        raise RuntimeError(
            f"train_eeg_only_gat: corrupt CV report {path}: mean_auc out of range"
        )
    folds = report.get("folds")
    expected_folds = {str(k) for k in range(1, int(cfg.N_FOLDS) + 1)}
    if not isinstance(folds, dict) or set(folds) != expected_folds:
        raise RuntimeError(
            f"train_eeg_only_gat: corrupt CV report {path}: expected "
            f"{cfg.N_FOLDS} fold entries"
        )
    for fold_key in sorted(expected_folds):
        row = folds[fold_key]
        if not isinstance(row, dict):
            raise RuntimeError(
                f"train_eeg_only_gat: corrupt CV report {path}: "
                f"fold {fold_key} is not an object"
            )
        auc = row.get("auc")
        if not _is_finite_number(auc) or not 0.0 <= float(auc) <= 1.0:
            raise RuntimeError(
                f"train_eeg_only_gat: corrupt CV report {path}: "
                f"fold {fold_key} has invalid auc"
            )
        if not isinstance(row.get("best_params"), dict) or not row["best_params"]:
            raise RuntimeError(
                f"train_eeg_only_gat: corrupt CV report {path}: "
                f"fold {fold_key} missing best_params"
            )
        for field in ("best_epoch", "n_train", "n_val"):
            if not _is_int(row.get(field)) or int(row[field]) <= 0:
                raise RuntimeError(
                    f"train_eeg_only_gat: corrupt CV report {path}: "
                    f"fold {fold_key} has invalid {field}"
                )
        if not _is_int(row.get("sampler_seed")):
            raise RuntimeError(
                f"train_eeg_only_gat: corrupt CV report {path}: "
                f"fold {fold_key} has invalid sampler_seed"
            )
        model_file = row.get("model_file")
        if not isinstance(model_file, str) or not model_file:
            raise RuntimeError(
                f"train_eeg_only_gat: corrupt CV report {path}: "
                f"fold {fold_key} missing model_file"
            )


def _validate_holdout_report(path, cfg, seed):
    report = _load_json_object(path, "holdout report")
    _check_fields(
        report,
        path,
        "holdout report",
        {
            "model": cfg.PRIMARY_MODEL,
            "modality": MODALITY,
            "seed": int(seed),
        },
    )
    for metric in (
        "auc",
        "auprc",
        "balanced_accuracy",
        "sensitivity",
        "specificity",
        "f1",
        "best_fold_auc",
    ):
        if not _is_finite_number(report.get(metric)):
            raise RuntimeError(
                f"train_eeg_only_gat: corrupt holdout report {path}: "
                f"missing finite {metric}"
            )
    if not 0.0 <= float(report["auc"]) <= 1.0:
        raise RuntimeError(
            f"train_eeg_only_gat: corrupt holdout report {path}: auc out of range"
        )
    n_patients = report.get("n_patients")
    n_good = report.get("n_good")
    n_poor = report.get("n_poor")
    if (
        not _is_int(n_patients)
        or not _is_int(n_good)
        or not _is_int(n_poor)
        or int(n_patients) <= 0
        or int(n_good) < 0
        or int(n_poor) < 0
        or int(n_good) + int(n_poor) != int(n_patients)
    ):
        raise RuntimeError(
            f"train_eeg_only_gat: corrupt holdout report {path}: "
            "inconsistent patient counts"
        )
    best_fold = report.get("best_fold")
    if not _is_int(best_fold) or not 1 <= int(best_fold) <= int(cfg.N_FOLDS):
        raise RuntimeError(
            f"train_eeg_only_gat: corrupt holdout report {path}: "
            "invalid best_fold"
        )
    for field in ("best_epoch", "n_pool_train"):
        if not _is_int(report.get(field)) or int(report[field]) <= 0:
            raise RuntimeError(
                f"train_eeg_only_gat: corrupt holdout report {path}: "
                f"invalid {field}"
            )


def _validate_npz(path, description, required_arrays, n_folds=None):
    if not path.is_file() or path.stat().st_size <= 0:
        raise RuntimeError(
            f"train_eeg_only_gat: corrupt {description} {path}: empty or not a file"
        )
    if not zipfile.is_zipfile(path):
        raise RuntimeError(
            f"train_eeg_only_gat: corrupt {description} {path}: not a zip archive"
        )
    try:
        with zipfile.ZipFile(path) as zf:
            if zf.testzip() is not None:
                raise RuntimeError(
                    f"train_eeg_only_gat: corrupt {description} {path}: CRC check failed"
                )
            names = set(zf.namelist())
            missing = [
                f"{name}.npy"
                for name in required_arrays
                if f"{name}.npy" not in names
            ]
            if missing:
                raise RuntimeError(
                    f"train_eeg_only_gat: corrupt {description} {path}: "
                    f"missing array(s) {missing}"
                )
    except (zipfile.BadZipFile, OSError) as exc:
        raise RuntimeError(
            f"train_eeg_only_gat: corrupt {description} {path}: {exc}"
        ) from exc

    try:
        import numpy as np
        with np.load(path, allow_pickle=False) as data:
            arrays = {name: np.asarray(data[name]) for name in required_arrays}
    except (ValueError, OSError, KeyError, zipfile.BadZipFile) as exc:
        raise RuntimeError(
            f"train_eeg_only_gat: corrupt {description} {path}: {exc}"
        ) from exc

    lengths = {name: int(arr.shape[0]) if arr.ndim == 1 else -1
               for name, arr in arrays.items()}
    if any(length <= 0 for length in lengths.values()) or len(set(lengths.values())) != 1:
        raise RuntimeError(
            f"train_eeg_only_gat: corrupt {description} {path}: "
            f"invalid array lengths/shapes {lengths}"
        )
    outcome = arrays["outcome"]
    prob = arrays["prob"]
    if not np.isin(outcome, (0, 1)).all():
        raise RuntimeError(
            f"train_eeg_only_gat: corrupt {description} {path}: "
            "outcome must contain only 0/1"
        )
    if not np.isfinite(prob).all() or (prob < 0).any() or (prob > 1).any():
        raise RuntimeError(
            f"train_eeg_only_gat: corrupt {description} {path}: "
            "probabilities must be finite in [0, 1]"
        )
    if n_folds is not None:
        fold = arrays["fold"]
        expected = set(range(1, int(n_folds) + 1))
        if not np.isin(fold, sorted(expected)).all() or set(fold.tolist()) != expected:
            raise RuntimeError(
                f"train_eeg_only_gat: corrupt {description} {path}: "
                f"fold tags must cover 1..{n_folds}"
            )
    return {
        "n_patients": lengths["patient_id"],
        "n_good": int((outcome == 0).sum()),
        "n_poor": int((outcome == 1).sum()),
    }


def _validate_model(path):
    if not path.is_file() or path.stat().st_size <= 0:
        raise RuntimeError(
            f"train_eeg_only_gat: corrupt final model artifact {path}: "
            "empty or not a file"
        )
    if not zipfile.is_zipfile(path):
        raise RuntimeError(
            f"train_eeg_only_gat: corrupt final model artifact {path}: "
            "not a torch zip archive"
        )
    try:
        with zipfile.ZipFile(path) as zf:
            if zf.testzip() is not None:
                raise RuntimeError(
                    f"train_eeg_only_gat: corrupt final model artifact {path}: "
                    "CRC check failed"
                )
            names = zf.namelist()
            if not names:
                raise RuntimeError(
                    f"train_eeg_only_gat: corrupt final model artifact {path}: "
                    "empty archive"
                )
            if not any(name == "data.pkl" or name.endswith("/data.pkl")
                       for name in names):
                raise RuntimeError(
                    f"train_eeg_only_gat: corrupt final model artifact {path}: "
                    "missing torch data.pkl"
                )
            if not any("/data/" in name or name.startswith("data/")
                       for name in names):
                raise RuntimeError(
                    f"train_eeg_only_gat: corrupt final model artifact {path}: "
                    "missing torch storages"
                )
    except (zipfile.BadZipFile, OSError) as exc:
        raise RuntimeError(
            f"train_eeg_only_gat: corrupt final model artifact {path}: {exc}"
        ) from exc


def _validate_existing(cfg, seed, artifacts):
    values = list(artifacts.values())
    present = [p for p in values if p.exists()]
    if not present:
        return False
    if len(present) != len(values):
        missing = [str(p) for p in values if not p.exists()]
        raise RuntimeError(
            "train_eeg_only_gat: incomplete existing B2 EEG-only artifacts: "
            "missing " + ", ".join(missing)
        )
    if not skip_if_valid(values, label="train_eeg_only_gat"):
        raise RuntimeError(
            "train_eeg_only_gat: incomplete/corrupt existing B2 EEG-only "
            "artifacts: " + ", ".join(str(p) for p in values)
        )
    _validate_cv_report(artifacts["cv_report"], cfg, seed)
    _validate_holdout_report(artifacts["holdout_report"], cfg, seed)
    _validate_npz(
        artifacts["val_predictions"],
        "validation predictions",
        ("patient_id", "outcome", "prob", "fold"),
        n_folds=int(cfg.N_FOLDS),
    )
    holdout_counts = _validate_npz(
        artifacts["holdout_predictions"],
        "holdout predictions",
        ("patient_id", "outcome", "prob"),
    )
    report = _load_json_object(artifacts["holdout_report"], "holdout report")
    expected_counts = {
        "n_patients": int(report["n_patients"]),
        "n_good": int(report["n_good"]),
        "n_poor": int(report["n_poor"]),
    }
    if holdout_counts != expected_counts:
        raise RuntimeError(
            f"train_eeg_only_gat: mismatched holdout predictions "
            f"{artifacts['holdout_predictions']} vs report "
            f"{artifacts['holdout_report']}: {holdout_counts} != {expected_counts}"
        )
    _validate_model(artifacts["final_model"])
    return True


def _execute(cfg, args, best_params):
    import copy

    import features.parquet_loader as pl
    import run_experiments as rx
    from graph.fold_graphs import plan_patients

    parsed = rx._parse_args([
        "--model", cfg.PRIMARY_MODEL,
        "--modality", cfg.PRIMARY_MODALITY,
        "--seed", str(args.seed),
        "--late-window",
        "--jobs", str(args.jobs),
        "--device", args.device,
    ])
    parsed.device = rx._resolve_device(
        None if parsed.device == "auto" else parsed.device
    )
    md = rx.load_patient_outcomes()
    plan = rx.build_plan(md, n_splits=parsed.n_folds)
    sub = pl.load_features(strict=True, reference_patients=plan.cv_pool_patients)
    sub = sub[sub["Patient_ID"].isin(plan_patients(plan))]
    store = rx.precompute_plan_te(plan, jobs=parsed.jobs)
    shared = {f.number: dict(best_params) for f in plan.folds}
    arm_args = copy.copy(parsed)
    return rx.run_gat_modality(
        MODALITY, arm_args, plan, sub, store, shared=shared
    )


def main(argv=None) -> int:
    cfg = setup_source_runtime()
    parser = make_parser(
        "Train the EEG-only GAT arm with the shared tuned multimodal config "
        "(Approach-B v2 defaults; README B2 shared-config ablation)."
    )
    parser.add_argument(
        "--jobs",
        type=int,
        default=(cfg.JOBS if cfg is not None else 8),
        help="TE precompute workers (default: %(default)s)",
    )
    args = parser.parse_args(argv)
    if cfg is None:
        print("train_eeg_only_gat: config_approach_b_v2 not available", file=sys.stderr)
        return 1

    prereq_path = cfg.artifact_paths(args.seed)["cv_gat_eeg_ecg"]
    artifacts = _expected_artifacts(cfg, args.seed)

    if args.dry_run:
        print_dry_plan(
            "train_eeg_only_gat Approach-B v2",
            [
                f"prerequisite_config: {prereq_path}",
                f"modality: {MODALITY}",
                f"seed={args.seed} device={args.device} jobs={args.jobs} "
                f"force={args.force}",
                *[f"{role}: {path}" for role, path in artifacts.items()],
                "call: run_experiments.run_gat_modality('eeg', args, plan, sub, "
                "store, shared={fold: best_params})",
            ],
        )
        return 0

    try:
        best_params = _load_prerequisite(prereq_path, cfg, args.seed)
        reuse = False if args.force else _validate_existing(
            cfg, args.seed, artifacts
        )
    except RuntimeError as exc:
        print(str(exc), file=sys.stderr)
        return 1

    if reuse:
        print(
            "train_eeg_only_gat: reusing valid Approach-B v2 EEG-only artifacts "
            f"({artifacts['cv_report']}, {artifacts['final_model']}); "
            "use --force to rerun"
        )
        return 0

    _execute(cfg, args, best_params)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
