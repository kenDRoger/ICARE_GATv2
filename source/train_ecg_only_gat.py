#!/usr/bin/env python3
from __future__ import annotations

import copy
import json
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

LABEL = "train_ecg_only_gat"
MODALITY = "ecg"


def _load_json_object(path, description):
    if not path.is_file():
        raise RuntimeError(f"{LABEL}: missing {description}: {path}")
    try:
        with path.open(encoding="utf-8") as fh:
            payload = json.load(fh)
    except (json.JSONDecodeError, UnicodeDecodeError, OSError) as exc:
        raise RuntimeError(
            f"{LABEL}: corrupt {description} {path}: {exc}"
        ) from exc
    if not isinstance(payload, dict):
        raise RuntimeError(
            f"{LABEL}: corrupt {description} {path}: expected JSON object"
        )
    return payload


def _check_fields(payload, path, description, expected):
    for key, value in expected.items():
        if payload.get(key) != value:
            raise RuntimeError(
                f"{LABEL}: mismatched {description} {path}: "
                f"{key}={payload.get(key)!r}, expected {value!r}"
            )


def _validate_shared_config(path, cfg, seed):
    report = _load_json_object(path, "prerequisite shared-config CV report")
    _check_fields(
        report,
        path,
        "prerequisite shared-config CV report",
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
            f"{LABEL}: mismatched prerequisite shared-config CV report {path}: "
            "missing best_params"
        )
    return report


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
    folds = report.get("folds")
    if not isinstance(folds, dict) or len(folds) != int(cfg.N_FOLDS):
        raise RuntimeError(
            f"{LABEL}: corrupt CV report {path}: expected "
            f"{cfg.N_FOLDS} fold entries"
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
    if report.get("auc") is None:
        raise RuntimeError(
            f"{LABEL}: mismatched holdout report {path}: missing auc"
        )
    if int(report.get("n_patients") or 0) <= 0:
        raise RuntimeError(
            f"{LABEL}: mismatched holdout report {path}: no patients"
        )


def _validate_npz(path, description):
    if not path.is_file() or path.stat().st_size <= 0:
        raise RuntimeError(
            f"{LABEL}: corrupt {description} {path}: empty or not a file"
        )
    if not zipfile.is_zipfile(path):
        raise RuntimeError(
            f"{LABEL}: corrupt {description} {path}: not a zip archive"
        )
    try:
        with zipfile.ZipFile(path) as zf:
            if zf.testzip() is not None:
                raise RuntimeError(
                    f"{LABEL}: corrupt {description} {path}: CRC check failed"
                )
            names = set(zf.namelist())
            missing = [
                f"{name}.npy"
                for name in ("patient_id", "outcome", "prob")
                if f"{name}.npy" not in names
            ]
            if missing:
                raise RuntimeError(
                    f"{LABEL}: corrupt {description} {path}: "
                    f"missing array(s) {missing}"
                )
    except (zipfile.BadZipFile, OSError) as exc:
        raise RuntimeError(
            f"{LABEL}: corrupt {description} {path}: {exc}"
        ) from exc


def _validate_model(path):
    if not path.is_file() or path.stat().st_size <= 0:
        raise RuntimeError(f"{LABEL}: corrupt final model artifact: {path}")


def _expected_artifacts(cfg, seed):
    paths = cfg.artifact_paths(seed)
    return {
        "cv_report": paths["cv_gat_ecg"],
        "holdout_report": paths["holdout_gat_ecg_report"],
        "holdout_npz": paths["holdout_gat_ecg_npz"],
        "val_npz": paths["val_gat_ecg_npz"],
        "model": cfg.MODELS_DIR / f"gat_ecg_final_s{int(seed)}.pt",
    }


def _validate_existing(cfg, seed, artifacts):
    values = list(artifacts.values())
    present = [p for p in values if p.exists()]
    if not present:
        return False
    if len(present) != len(values):
        missing = [str(p) for p in values if not p.exists()]
        raise RuntimeError(
            f"{LABEL}: incomplete existing B2 ECG arm state: missing "
            + ", ".join(missing)
        )
    if not skip_if_valid(values, label=LABEL):
        raise RuntimeError(
            f"{LABEL}: incomplete/corrupt existing B2 ECG arm artifacts: "
            + ", ".join(str(p) for p in values)
        )
    _validate_cv_report(artifacts["cv_report"], cfg, seed)
    _validate_holdout_report(artifacts["holdout_report"], cfg, seed)
    _validate_npz(artifacts["holdout_npz"], "holdout predictions")
    _validate_npz(artifacts["val_npz"], "validation predictions")
    _validate_model(artifacts["model"])
    return True


def _run_shared_ecg(cfg, args, shared_report_path):
    import features.parquet_loader as pl
    import run_experiments as rx
    from graph.fold_graphs import plan_patients

    argv = [
        "--model", cfg.PRIMARY_MODEL,
        "--modality", cfg.PRIMARY_MODALITY,
        "--seed", str(args.seed),
        "--device", args.device,
        "--jobs", str(cfg.JOBS),
    ]
    if cfg.LATE_WINDOW:
        argv.append("--late-window")

    args0 = rx._parse_args(argv)
    args0.device = rx._resolve_device(
        None if args0.device == "auto" else args0.device
    )
    md = rx.load_patient_outcomes()
    plan = rx.build_plan(md, n_splits=args0.n_folds)
    sub = pl.load_features(strict=True, reference_patients=plan.cv_pool_patients)
    sub = sub[sub["Patient_ID"].isin(plan_patients(plan))]
    store = rx.precompute_plan_te(plan, jobs=args0.jobs)
    params = _load_json_object(
        shared_report_path, "prerequisite shared-config CV report"
    )["best_params"]
    shared = {f.number: dict(params) for f in plan.folds}
    arm_args = copy.copy(args0)
    rx.run_gat_modality(MODALITY, arm_args, plan, sub, store, shared=shared)
    return 0


def main(argv=None) -> int:
    cfg = setup_source_runtime()
    parser = make_parser(
        "Train the ECG-only GAT arm with the shared tuned multimodal config "
        "(Approach-B v2 defaults; README B2 shared-config ablation)."
    )
    args = parser.parse_args(argv)
    if cfg is None:
        print(f"{LABEL}: config_approach_b_v2 not available", file=sys.stderr)
        return 1

    shared_path = cfg.artifact_paths(args.seed)["cv_gat_eeg_ecg"]
    artifacts = _expected_artifacts(cfg, args.seed)

    if args.dry_run:
        print_dry_plan(
            "train_ecg_only_gat Approach-B v2 (shared-config ablation, "
            "modality=ecg)",
            [
                f"shared_config: {shared_path} (best_params per fold)",
                *[f"artifact: {p}" for p in artifacts.values()],
                f"seed={args.seed} device={args.device} jobs={cfg.JOBS} "
                f"force={args.force}",
                "planned call: run_experiments.run_gat_modality("
                "'ecg', ..., shared=cv_gat_eeg_ecg best_params) after "
                "load_features/plan_patients/precompute_plan_te",
            ],
        )
        return 0

    try:
        _validate_shared_config(shared_path, cfg, args.seed)
        exists = _validate_existing(cfg, args.seed, artifacts)
    except RuntimeError as exc:
        print(str(exc), file=sys.stderr)
        return 1

    if exists and not args.force:
        print(
            f"{LABEL}: reusing valid Approach-B v2 ECG-only GAT artifacts "
            f"({len(artifacts)} files); use --force to rerun"
        )
        return 0

    try:
        return _run_shared_ecg(cfg, args, shared_path)
    except Exception as exc:
        print(f"{LABEL}: failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
