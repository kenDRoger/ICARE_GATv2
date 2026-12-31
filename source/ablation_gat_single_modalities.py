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

LABEL = "ablation_gat_single_modalities"
MODALITIES = ("eeg", "ecg")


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


def _validate_cv_report(path, cfg, seed, modality):
    report = _load_json_object(path, f"{modality} CV report")
    _check_fields(
        report,
        path,
        f"{modality} CV report",
        {
            "model": cfg.PRIMARY_MODEL,
            "modality": modality,
            "seed": int(seed),
            "n_folds": int(cfg.N_FOLDS),
        },
    )
    folds = report.get("folds")
    if not isinstance(folds, dict) or len(folds) != int(cfg.N_FOLDS):
        raise RuntimeError(
            f"{LABEL}: corrupt {modality} CV report {path}: expected "
            f"{cfg.N_FOLDS} fold entries"
        )


def _validate_holdout_report(path, cfg, seed, modality):
    report = _load_json_object(path, f"{modality} holdout report")
    _check_fields(
        report,
        path,
        f"{modality} holdout report",
        {
            "model": cfg.PRIMARY_MODEL,
            "modality": modality,
            "seed": int(seed),
        },
    )
    if report.get("auc") is None:
        raise RuntimeError(
            f"{LABEL}: mismatched {modality} holdout report {path}: missing auc"
        )
    if int(report.get("n_patients") or 0) <= 0:
        raise RuntimeError(
            f"{LABEL}: mismatched {modality} holdout report {path}: no patients"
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


def _validate_model(path, modality):
    if not path.is_file() or path.stat().st_size <= 0:
        raise RuntimeError(
            f"{LABEL}: corrupt {modality} final model artifact: {path}"
        )


def _expected_artifacts(cfg, seed, modality):
    paths = cfg.artifact_paths(seed)
    return {
        "cv_report": paths[f"cv_gat_{modality}"],
        "holdout_report": paths[f"holdout_gat_{modality}_report"],
        "holdout_npz": paths[f"holdout_gat_{modality}_npz"],
        "val_npz": paths[f"val_gat_{modality}_npz"],
        "model": cfg.MODELS_DIR / f"gat_{modality}_final_s{int(seed)}.pt",
    }


def _validate_existing(cfg, seed, modality, artifacts):
    values = list(artifacts.values())
    present = [p for p in values if p.exists()]
    if not present:
        return False
    if len(present) != len(values):
        missing = [str(p) for p in values if not p.exists()]
        raise RuntimeError(
            f"{LABEL}: incomplete existing B2 {modality} state: missing "
            + ", ".join(missing)
        )
    if not skip_if_valid(values, label=LABEL):
        raise RuntimeError(
            f"{LABEL}: incomplete/corrupt existing B2 {modality} artifacts: "
            + ", ".join(str(p) for p in values)
        )
    _validate_cv_report(artifacts["cv_report"], cfg, seed, modality)
    _validate_holdout_report(artifacts["holdout_report"], cfg, seed, modality)
    _validate_npz(artifacts["holdout_npz"], f"{modality} holdout predictions")
    _validate_npz(artifacts["val_npz"], f"{modality} validation predictions")
    _validate_model(artifacts["model"], modality)
    return True


def _run_shared_ablations(cfg, args, shared_report_path, modalities):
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
    for modality in modalities:
        arm_args = copy.copy(args0)
        rx.run_gat_modality(modality, arm_args, plan, sub, store, shared=shared)
    return 0


def main(argv=None) -> int:
    cfg = setup_source_runtime()
    parser = make_parser(
        "Run the shared-config multimodal-params ablation for EEG-only and "
        "ECG-only GAT (Approach-B v2 defaults; README B2 ablation)."
    )
    args = parser.parse_args(argv)
    if cfg is None:
        print(f"{LABEL}: config_approach_b_v2 not available", file=sys.stderr)
        return 1

    shared_path = cfg.artifact_paths(args.seed)["cv_gat_eeg_ecg"]
    artifacts = {
        modality: _expected_artifacts(cfg, args.seed, modality)
        for modality in MODALITIES
    }

    if args.dry_run:
        planned = [
            f"shared_config: {shared_path} (best_params per fold)",
            f"seed={args.seed} device={args.device} jobs={cfg.JOBS} "
            f"force={args.force}",
        ]
        for modality in MODALITIES:
            planned.extend(
                f"{modality} artifact: {path}"
                for path in artifacts[modality].values()
            )
            planned.append(
                "planned call: run_experiments.run_gat_modality("
                f"'{modality}', ..., shared=cv_gat_eeg_ecg best_params) "
                "after load_features/plan_patients/precompute_plan_te"
            )
        print_dry_plan(f"{LABEL} Approach-B v2", planned)
        return 0

    try:
        _validate_shared_config(shared_path, cfg, args.seed)
        pending = []
        for modality in MODALITIES:
            exists = _validate_existing(
                cfg, args.seed, modality, artifacts[modality]
            )
            if exists and not args.force:
                print(
                    f"{LABEL}: reusing valid Approach-B v2 {modality}-only GAT "
                    f"artifacts ({len(artifacts[modality])} files); "
                    "use --force to rerun"
                )
                continue
            pending.append(modality)
    except RuntimeError as exc:
        print(str(exc), file=sys.stderr)
        return 1

    if not pending:
        return 0

    try:
        return _run_shared_ablations(cfg, args, shared_path, pending)
    except Exception as exc:
        print(f"{LABEL}: failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
