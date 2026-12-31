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

MODEL = "resnet"
MODALITY = "eeg_ecg"
PREFIX = "train_untuned_resnet"


def _expected_artifacts(cfg, seed):
    paths = cfg.artifact_paths(seed)
    return {
        "cv_report": paths["cv_resnet_eeg_ecg"],
        "val_predictions": paths["val_resnet_eeg_ecg_npz"],
        "holdout_report": paths["holdout_resnet_eeg_ecg_report"],
        "holdout_predictions": paths["holdout_resnet_eeg_ecg_npz"],
        "final_model": paths["model_resnet_eeg_ecg_final"],
    }


def _load_json_object(path, label):
    if not path.is_file():
        raise RuntimeError(f"{PREFIX}: corrupt {label} is not a file: {path}")
    try:
        with path.open(encoding="utf-8") as fh:
            payload = json.load(fh)
    except (json.JSONDecodeError, UnicodeDecodeError, OSError) as exc:
        raise RuntimeError(
            f"{PREFIX}: corrupt {label} {path}: {exc}"
        ) from exc
    if not isinstance(payload, dict):
        raise RuntimeError(
            f"{PREFIX}: corrupt {label} {path}: expected JSON object"
        )
    return payload


def _check_identity(report, path, label, seed):
    expected = {"model": MODEL, "modality": MODALITY, "seed": int(seed)}
    for key, value in expected.items():
        if report.get(key) != value:
            raise RuntimeError(
                f"{PREFIX}: mismatched {label} {path}: "
                f"{key}={report.get(key)!r}, expected {value!r}"
            )


def _validate_cv_report(path, cfg, seed):
    report = _load_json_object(path, "CV report")
    _check_identity(report, path, "CV report", seed)
    if report.get("n_folds") != int(cfg.N_FOLDS):
        raise RuntimeError(
            f"{PREFIX}: mismatched CV report {path}: "
            f"n_folds={report.get('n_folds')!r}, expected {cfg.N_FOLDS!r}"
        )
    folds = report.get("folds")
    if not isinstance(folds, dict) or len(folds) != int(cfg.N_FOLDS):
        raise RuntimeError(
            f"{PREFIX}: corrupt CV report {path}: expected "
            f"{cfg.N_FOLDS} fold entries"
        )


def _validate_holdout_report(path, seed):
    report = _load_json_object(path, "holdout report")
    _check_identity(report, path, "holdout report", seed)
    if report.get("auc") is None:
        raise RuntimeError(
            f"{PREFIX}: mismatched holdout report {path}: missing auc"
        )
    if int(report.get("n_patients") or 0) <= 0:
        raise RuntimeError(
            f"{PREFIX}: mismatched holdout report {path}: no patients"
        )


def _validate_npz(path, label, require_fold=False):
    if not path.is_file() or path.stat().st_size <= 0:
        raise RuntimeError(
            f"{PREFIX}: corrupt {label} {path}: empty or not a file"
        )
    if not zipfile.is_zipfile(path):
        raise RuntimeError(
            f"{PREFIX}: corrupt {label} {path}: not a zip archive"
        )
    required = ["patient_id", "outcome", "prob"]
    if require_fold:
        required.append("fold")
    try:
        with zipfile.ZipFile(path) as zf:
            if zf.testzip() is not None:
                raise RuntimeError(
                    f"{PREFIX}: corrupt {label} {path}: CRC check failed"
                )
            names = set(zf.namelist())
            missing = [
                f"{name}.npy"
                for name in required
                if f"{name}.npy" not in names
            ]
            if missing:
                raise RuntimeError(
                    f"{PREFIX}: corrupt {label} {path}: "
                    f"missing array(s) {missing}"
                )
    except (zipfile.BadZipFile, OSError) as exc:
        raise RuntimeError(
            f"{PREFIX}: corrupt {label} {path}: {exc}"
        ) from exc


def _validate_present(cfg, seed, present, expected):
    if not skip_if_valid(
        [expected[role] for role in present], label=PREFIX
    ):
        raise RuntimeError(
            f"{PREFIX}: incomplete/corrupt existing B2 untuned ResNet "
            "artifacts: "
            + ", ".join(str(expected[role]) for role in present)
        )
    if "cv_report" in present:
        _validate_cv_report(expected["cv_report"], cfg, seed)
    if "val_predictions" in present:
        _validate_npz(expected["val_predictions"], "val predictions",
                      require_fold=True)
    if "holdout_report" in present:
        _validate_holdout_report(expected["holdout_report"], seed)
    if "holdout_predictions" in present:
        _validate_npz(expected["holdout_predictions"], "holdout predictions")
    if "final_model" in present:
        path = expected["final_model"]
        if not path.is_file() or path.stat().st_size <= 0:
            raise RuntimeError(
                f"{PREFIX}: corrupt final model artifact {path}: "
                "empty or not a file"
            )


def _commands(args):
    base = [
        "--model", MODEL,
        "--modality", MODALITY,
        "--seed", str(args.seed),
        "--late-window",
    ]
    full = base + ["--device", args.device]
    final_only = base + ["--final-only", "--device", args.device]
    return full, final_only


def main(argv=None) -> int:
    cfg = setup_source_runtime()
    parser = make_parser(
        "Train the untuned late-window 1-D ResNet arm for Approach-B v2 "
        "(no-argument defaults; reuses valid existing artifacts)."
    )
    args = parser.parse_args(argv)
    if cfg is None:
        print(
            f"{PREFIX}: config_approach_b_v2 not available",
            file=sys.stderr,
        )
        return 1

    script = cfg.LIB_DIR / "run_experiments.py"
    full_cmd, final_only_cmd = _commands(args)
    expected = _expected_artifacts(cfg, args.seed)

    if args.dry_run:
        run_python_file(script, full_cmd, dry_run=True)
        run_python_file(script, final_only_cmd, dry_run=True)
        return 0

    present = [role for role, path in expected.items() if path.exists()]
    cv_roles = {"cv_report", "val_predictions"}
    final_roles = {"holdout_report", "holdout_predictions", "final_model"}

    try:
        if not present:
            return run_python_file(script, full_cmd, dry_run=False)

        if set(present) == cv_roles:
            _validate_present(cfg, args.seed, present, expected)
            return run_python_file(script, final_only_cmd, dry_run=False)

        if len(present) == len(expected):
            _validate_present(cfg, args.seed, present, expected)
            if not args.force:
                print(
                    f"{PREFIX}: reusing valid Approach-B v2 untuned ResNet "
                    f"artifacts ({len(expected)} files); use --force to rerun"
                )
                return 0
            return run_python_file(script, full_cmd, dry_run=False)

        missing = [role for role in expected if role not in present]
        raise RuntimeError(
            f"{PREFIX}: incomplete existing B2 untuned ResNet state: missing "
            + ", ".join(
                f"{role} ({expected[role]})" for role in missing
            )
        )
    except (RuntimeError, OSError) as exc:
        print(str(exc), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
