#!/usr/bin/env python3
from __future__ import annotations

import json
import sqlite3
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
    run_python_file,
    setup_source_runtime,
    skip_if_valid,
)

STUDY_NAME = "gat_cv"


def _validate_cv_report(path, cfg, seed):
    try:
        with path.open(encoding="utf-8") as fh:
            report = json.load(fh)
    except (json.JSONDecodeError, UnicodeDecodeError, OSError) as exc:
        raise RuntimeError(
            f"train_tuned_gat: corrupt CV report {path}: {exc}"
        ) from exc
    if not isinstance(report, dict):
        raise RuntimeError(
            f"train_tuned_gat: corrupt CV report {path}: expected JSON object"
        )
    expected = {
        "model": cfg.PRIMARY_MODEL,
        "modality": cfg.PRIMARY_MODALITY,
        "seed": int(seed),
        "n_folds": int(cfg.N_FOLDS),
    }
    for key, value in expected.items():
        if report.get(key) != value:
            raise RuntimeError(
                f"train_tuned_gat: mismatched CV report {path}: "
                f"{key}={report.get(key)!r}, expected {value!r}"
            )
    best_params = report.get("best_params")
    folds = report.get("folds")
    if not isinstance(best_params, dict) or not best_params:
        raise RuntimeError(
            f"train_tuned_gat: mismatched CV report {path}: missing best_params"
        )
    if not isinstance(folds, dict) or not folds:
        raise RuntimeError(
            f"train_tuned_gat: mismatched CV report {path}: missing folds"
        )


def _validate_holdout_report(path, cfg, seed):
    try:
        with path.open(encoding="utf-8") as fh:
            report = json.load(fh)
    except (json.JSONDecodeError, UnicodeDecodeError, OSError) as exc:
        raise RuntimeError(
            f"train_tuned_gat: corrupt holdout report {path}: {exc}"
        ) from exc
    if not isinstance(report, dict):
        raise RuntimeError(
            f"train_tuned_gat: corrupt holdout report {path}: expected JSON object"
        )
    expected = {
        "model": cfg.PRIMARY_MODEL,
        "modality": cfg.PRIMARY_MODALITY,
        "seed": int(seed),
    }
    for key, value in expected.items():
        if report.get(key) != value:
            raise RuntimeError(
                f"train_tuned_gat: mismatched holdout report {path}: "
                f"{key}={report.get(key)!r}, expected {value!r}"
            )
    if report.get("auc") is None:
        raise RuntimeError(
            f"train_tuned_gat: mismatched holdout report {path}: missing auc"
        )
    if int(report.get("n_patients") or 0) <= 0:
        raise RuntimeError(
            f"train_tuned_gat: mismatched holdout report {path}: no patients"
        )


def _validate_npz(path, required_arrays):
    if not path.is_file() or path.stat().st_size <= 0:
        raise RuntimeError(f"train_tuned_gat: corrupt npz {path}: empty or not a file")
    if not zipfile.is_zipfile(path):
        raise RuntimeError(f"train_tuned_gat: corrupt npz {path}: not a zip archive")
    try:
        with zipfile.ZipFile(path) as zf:
            if zf.testzip() is not None:
                raise RuntimeError(
                    f"train_tuned_gat: corrupt npz {path}: CRC check failed"
                )
            names = set(zf.namelist())
            missing = [f"{name}.npy" for name in required_arrays
                       if f"{name}.npy" not in names]
            if missing:
                raise RuntimeError(
                    f"train_tuned_gat: corrupt npz {path}: "
                    f"missing array(s) {missing}"
                )
    except (zipfile.BadZipFile, OSError) as exc:
        raise RuntimeError(f"train_tuned_gat: corrupt npz {path}: {exc}") from exc


def _validate_study_db(path):
    if not path.is_file() or path.stat().st_size <= 0:
        raise RuntimeError(
            f"train_tuned_gat: corrupt study DB {path}: empty or not a file"
        )
    with path.open("rb") as fh:
        if fh.read(16) != b"SQLite format 3\x00":
            raise RuntimeError(
                f"train_tuned_gat: corrupt study DB {path}: not an SQLite database"
            )
    try:
        conn = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    except sqlite3.Error as exc:
        raise RuntimeError(
            f"train_tuned_gat: corrupt study DB {path}: {exc}"
        ) from exc
    try:
        tables = {
            row[0]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            )
        }
        if not {"studies", "trials"}.issubset(tables):
            raise RuntimeError(
                f"train_tuned_gat: corrupt study DB {path}: missing Optuna schema"
            )
        names = {row[0] for row in conn.execute("SELECT study_name FROM studies")}
        if STUDY_NAME not in names:
            raise RuntimeError(
                f"train_tuned_gat: mismatched study DB {path}: "
                f"expected study {STUDY_NAME!r}, found {sorted(names)!r}"
            )
        n_trials = conn.execute("SELECT COUNT(*) FROM trials").fetchone()[0]
        if int(n_trials) <= 0:
            raise RuntimeError(
                f"train_tuned_gat: mismatched study DB {path}: "
                f"study {STUDY_NAME!r} has no trials"
            )
    except sqlite3.Error as exc:
        raise RuntimeError(
            f"train_tuned_gat: corrupt study DB {path}: {exc}"
        ) from exc
    finally:
        conn.close()


def _expected_paths(cfg, seed):
    paths = cfg.artifact_paths(seed)
    return [
        paths["cv_gat_eeg_ecg"],
        paths["hpo_gat_study_db"],
        paths["val_gat_eeg_ecg_npz"],
        paths["holdout_gat_eeg_ecg_report"],
        paths["holdout_gat_eeg_ecg_npz"],
        paths["model_gat_eeg_ecg_final"],
    ]


def _validate_existing(cfg, args, paths):
    existing = [p for p in paths if p.exists()]
    if not existing:
        return False
    if len(existing) != len(paths):
        missing = [p for p in paths if not p.exists()]
        raise RuntimeError(
            "train_tuned_gat: incomplete existing B2 tuned GAT state: missing "
            + ", ".join(str(p) for p in missing)
        )
    if not skip_if_valid(paths, label="train_tuned_gat"):
        raise RuntimeError(
            "train_tuned_gat: incomplete/corrupt existing B2 tuned GAT artifacts: "
            + ", ".join(str(p) for p in paths)
        )
    (
        cv_report,
        study_db,
        val_npz,
        holdout_report,
        holdout_npz,
        model_file,
    ) = paths
    _validate_cv_report(cv_report, cfg, args.seed)
    _validate_study_db(study_db)
    _validate_npz(val_npz, ("patient_id", "outcome", "prob"))
    _validate_holdout_report(holdout_report, cfg, args.seed)
    _validate_npz(holdout_npz, ("patient_id", "outcome", "prob"))
    if model_file.stat().st_size <= 0:
        raise RuntimeError(
            f"train_tuned_gat: corrupt model artifact {model_file}: empty"
        )
    return True


def _command(cfg, args):
    return [
        "--model", cfg.PRIMARY_MODEL,
        "--modality", cfg.PRIMARY_MODALITY,
        "--seed", str(args.seed),
        "--late-window",
        "--search", cfg.GAT_SEARCH,
        "--device", args.device,
        "--jobs", str(cfg.JOBS),
    ]


def main(argv=None) -> int:
    cfg = setup_source_runtime()
    parser = make_parser(
        "Train the selected tuned multimodal GAT arm (Approach-B v2 "
        "defaults; README B2 combined study/refit/holdout command)."
    )
    args = parser.parse_args(argv)
    if cfg is None:
        print(
            "train_tuned_gat: config_approach_b_v2 not available",
            file=sys.stderr,
        )
        return 1

    script = cfg.LIB_DIR / "run_experiments.py"
    cmd_args = _command(cfg, args)
    paths = _expected_paths(cfg, args.seed)

    if args.dry_run:
        print_dry_plan(
            "train_tuned_gat Approach-B v2 (combined study/refit/holdout)",
            [
                f"seed={args.seed} device={args.device} force={args.force}",
                *[f"artifact: {p}" for p in paths],
            ],
        )
        return run_python_file(script, cmd_args, dry_run=True)

    try:
        exists = _validate_existing(cfg, args, paths)
    except RuntimeError as exc:
        print(str(exc), file=sys.stderr)
        return 1

    if exists and not args.force:
        print(
            "train_tuned_gat: reusing valid Approach-B v2 combined tuned GAT "
            f"artifacts ({len(paths)} files); use --force to rerun"
        )
        return 0

    return run_python_file(script, cmd_args, dry_run=False)


if __name__ == "__main__":
    raise SystemExit(main())
