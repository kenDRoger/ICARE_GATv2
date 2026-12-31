#!/usr/bin/env python3
from __future__ import annotations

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
    run_python_file,
    setup_source_runtime,
    skip_if_valid,
)


def _load_json_object(path, label):
    if not path.is_file():
        raise RuntimeError(f"train_untuned_rf: corrupt {label} is not a file: {path}")
    try:
        with path.open(encoding="utf-8") as fh:
            payload = json.load(fh)
    except (json.JSONDecodeError, UnicodeDecodeError, OSError) as exc:
        raise RuntimeError(
            f"train_untuned_rf: corrupt {label} {path}: {exc}"
        ) from exc
    if not isinstance(payload, dict):
        raise RuntimeError(
            f"train_untuned_rf: corrupt {label} {path}: expected JSON object"
        )
    return payload


def _check_identity(report, path, label, model, modality, seed):
    expected = {"model": model, "modality": modality, "seed": int(seed)}
    for key, value in expected.items():
        if report.get(key) != value:
            raise RuntimeError(
                f"train_untuned_rf: mismatched {label} {path}: "
                f"{key}={report.get(key)!r}, expected {value!r}"
            )


def _validate_cv_report(path, cfg, model, modality, seed):
    report = _load_json_object(path, "CV report")
    _check_identity(report, path, "CV report", model, modality, seed)
    if report.get("n_folds") != int(cfg.N_FOLDS):
        raise RuntimeError(
            f"train_untuned_rf: mismatched CV report {path}: "
            f"n_folds={report.get('n_folds')!r}, expected {cfg.N_FOLDS!r}"
        )
    folds = report.get("folds")
    if not isinstance(folds, dict) or len(folds) != int(cfg.N_FOLDS):
        raise RuntimeError(
            f"train_untuned_rf: corrupt CV report {path}: expected "
            f"{cfg.N_FOLDS} fold entries"
        )


def _validate_holdout_report(path, cfg, model, modality, seed):
    report = _load_json_object(path, "holdout report")
    _check_identity(report, path, "holdout report", model, modality, seed)
    if report.get("auc") is None:
        raise RuntimeError(
            f"train_untuned_rf: mismatched holdout report {path}: missing auc"
        )
    if int(report.get("n_patients") or 0) <= 0:
        raise RuntimeError(
            f"train_untuned_rf: mismatched holdout report {path}: no patients"
        )


def _validate_npz(path, label):
    if not path.is_file() or path.stat().st_size <= 0:
        raise RuntimeError(
            f"train_untuned_rf: corrupt {label} {path}: empty or not a file"
        )
    if not zipfile.is_zipfile(path):
        raise RuntimeError(
            f"train_untuned_rf: corrupt {label} {path}: not a zip archive"
        )
    try:
        with zipfile.ZipFile(path) as zf:
            if zf.testzip() is not None:
                raise RuntimeError(
                    f"train_untuned_rf: corrupt {label} {path}: CRC check failed"
                )
            names = set(zf.namelist())
            missing = [
                f"{name}.npy"
                for name in ("patient_id", "outcome", "prob")
                if f"{name}.npy" not in names
            ]
            if missing:
                raise RuntimeError(
                    f"train_untuned_rf: corrupt {label} {path}: "
                    f"missing array(s) {missing}"
                )
    except (zipfile.BadZipFile, OSError) as exc:
        raise RuntimeError(
            f"train_untuned_rf: corrupt {label} {path}: {exc}"
        ) from exc


def _expected_paths(cfg, seed):
    paths = cfg.artifact_paths(seed)
    return [
        paths["cv_rf_eeg_ecg"],
        paths["val_rf_eeg_ecg_npz"],
        paths["holdout_rf_eeg_ecg_report"],
        paths["holdout_rf_eeg_ecg_npz"],
        paths["model_rf_eeg_ecg_final"],
    ]


def _validate_existing(cfg, args, model, modality, paths):
    existing = [p for p in paths if p.exists()]
    if not existing:
        return False
    if len(existing) != len(paths):
        missing = [p for p in paths if not p.exists()]
        raise RuntimeError(
            "train_untuned_rf: incomplete existing B2 untuned RF state: missing "
            + ", ".join(str(p) for p in missing)
        )
    try:
        if not skip_if_valid(paths, label="train_untuned_rf"):
            raise RuntimeError(
                "train_untuned_rf: incomplete/corrupt existing B2 untuned RF "
                "artifacts: " + ", ".join(str(p) for p in paths)
            )
    except (RuntimeError, OSError) as exc:
        raise RuntimeError(str(exc)) from exc

    cv_report, val_npz, holdout_report, holdout_npz, model_file = paths
    _validate_cv_report(cv_report, cfg, model, modality, args.seed)
    _validate_npz(val_npz, "val predictions")
    _validate_holdout_report(holdout_report, cfg, model, modality, args.seed)
    _validate_npz(holdout_npz, "holdout predictions")
    if not model_file.is_file() or model_file.stat().st_size <= 0:
        raise RuntimeError(
            f"train_untuned_rf: corrupt model artifact {model_file}: empty or not a file"
        )
    return True


def _command(cfg, args, model, modality):
    return [
        "--model", model,
        "--modality", modality,
        "--seed", str(args.seed),
        "--late-window",
        "--device", args.device,
        "--jobs", str(cfg.JOBS),
    ]


def main(argv=None) -> int:
    cfg = setup_source_runtime()
    parser = make_parser(
        "Train the untuned late-window Random Forest arm for Approach-B v2 "
        "(no-argument defaults; reuses valid existing artifacts)."
    )
    args = parser.parse_args(argv)
    if cfg is None:
        print(
            "train_untuned_rf: config_approach_b_v2 not available",
            file=sys.stderr,
        )
        return 1

    arm = cfg.HOLD_PLAN["untuned_rf"]
    model, modality = arm["model"], arm["modality"]
    script = cfg.LIB_DIR / "run_experiments.py"
    cmd_args = _command(cfg, args, model, modality)
    paths = _expected_paths(cfg, args.seed)

    if args.dry_run:
        return run_python_file(script, cmd_args, dry_run=True)

    try:
        exists = _validate_existing(cfg, args, model, modality, paths)
    except (RuntimeError, OSError) as exc:
        print(str(exc), file=sys.stderr)
        return 1

    if exists and not args.force:
        print(
            "train_untuned_rf: reusing valid Approach-B v2 untuned RF artifacts "
            f"({len(paths)} files); use --force to rerun"
        )
        return 0

    return run_python_file(script, cmd_args, dry_run=False)


if __name__ == "__main__":
    raise SystemExit(main())
