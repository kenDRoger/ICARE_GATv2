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

CHILD_SEED = 42


def _expected_paths(cfg, seed):
    paths = cfg.artifact_paths(seed)
    return [
        paths["holdout_rf_tuned_eeg_ecg_report"],
        paths["holdout_rf_tuned_eeg_ecg_npz"],
    ]


def _validate_report(path, cfg, seed):
    try:
        with path.open(encoding="utf-8") as fh:
            report = json.load(fh)
    except (json.JSONDecodeError, UnicodeDecodeError, OSError) as exc:
        raise RuntimeError(
            f"train_tuned_rf: corrupt holdout report {path}: {exc}"
        ) from exc
    if not isinstance(report, dict):
        raise RuntimeError(
            f"train_tuned_rf: corrupt holdout report {path}: expected JSON object"
        )
    expected = {
        "model": "rf_tuned",
        "modality": cfg.PRIMARY_MODALITY,
        "seed": int(seed),
    }
    for key, value in expected.items():
        if report.get(key) != value:
            raise RuntimeError(
                f"train_tuned_rf: mismatched holdout report {path}: "
                f"{key}={report.get(key)!r}, expected {value!r}"
            )
    if report.get("auc") is None:
        raise RuntimeError(
            f"train_tuned_rf: mismatched holdout report {path}: missing auc"
        )
    if int(report.get("n_patients") or 0) <= 0:
        raise RuntimeError(
            f"train_tuned_rf: mismatched holdout report {path}: no patients"
        )


def _validate_npz(path):
    if not path.is_file() or path.stat().st_size <= 0:
        raise RuntimeError(
            f"train_tuned_rf: corrupt npz {path}: empty or not a file"
        )
    if not zipfile.is_zipfile(path):
        raise RuntimeError(
            f"train_tuned_rf: corrupt npz {path}: not a zip archive"
        )
    try:
        with zipfile.ZipFile(path) as zf:
            if zf.testzip() is not None:
                raise RuntimeError(
                    f"train_tuned_rf: corrupt npz {path}: CRC check failed"
                )
            names = set(zf.namelist())
            missing = [
                f"{name}.npy"
                for name in ("patient_id", "outcome", "prob")
                if f"{name}.npy" not in names
            ]
            if missing:
                raise RuntimeError(
                    f"train_tuned_rf: corrupt npz {path}: "
                    f"missing array(s) {missing}"
                )
    except (zipfile.BadZipFile, OSError) as exc:
        raise RuntimeError(f"train_tuned_rf: corrupt npz {path}: {exc}") from exc


def _validate_existing(cfg, seed, paths):
    existing = [p for p in paths if p.exists()]
    if not existing:
        return False
    if len(existing) != len(paths):
        missing = [p for p in paths if not p.exists()]
        raise RuntimeError(
            "train_tuned_rf: incomplete existing B2 tuned RF state: missing "
            + ", ".join(str(p) for p in missing)
        )
    if not skip_if_valid(paths, label="train_tuned_rf"):
        raise RuntimeError(
            "train_tuned_rf: incomplete/corrupt existing B2 tuned RF artifacts: "
            + ", ".join(str(p) for p in paths)
        )
    report, npz = paths
    _validate_report(report, cfg, seed)
    _validate_npz(npz)
    return True


def main(argv=None) -> int:
    cfg = setup_source_runtime()
    parser = make_parser(
        "Train/evaluate the tuned multimodal Random Forest holdout arm "
        "(Approach-B v2 defaults; README B2 fixed-seed command)."
    )
    args = parser.parse_args(argv)
    if cfg is None:
        print(
            "train_tuned_rf: config_approach_b_v2 not available",
            file=sys.stderr,
        )
        return 1

    if args.seed != CHILD_SEED:
        print(
            "train_tuned_rf: --seed is unsupported for the tuned RF holdout "
            f"arm: copied script fixes SEED={CHILD_SEED} and reads "
            f"rf_tuned_s{CHILD_SEED}.json (got --seed {args.seed})",
            file=sys.stderr,
        )
        return 1

    script = SOURCE_LIB / "run_tuned_rf_holdout.py"

    if args.dry_run:
        return run_python_file(script, [], dry_run=True)

    paths = _expected_paths(cfg, args.seed)
    try:
        exists = _validate_existing(cfg, args.seed, paths)
    except RuntimeError as exc:
        print(str(exc), file=sys.stderr)
        return 1

    if exists and not args.force:
        print(
            "train_tuned_rf: reusing valid Approach-B v2 tuned RF holdout "
            f"artifacts ({len(paths)} files); use --force to rerun"
        )
        return 0

    return run_python_file(script, [], dry_run=False)


if __name__ == "__main__":
    raise SystemExit(main())
