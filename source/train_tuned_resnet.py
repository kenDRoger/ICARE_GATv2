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
    run_python_file,
    setup_source_runtime,
    skip_if_valid,
)

MODEL_TAG = "resnet_tuned"
STUDY_NAME = "resnet_tuned_cv"


def _expected_paths(cfg, seed):
    paths = cfg.artifact_paths(seed)
    return list(dict.fromkeys([
        paths["holdout_resnet_tuned_eeg_ecg_npz"],
        paths["val_resnet_tuned_eeg_ecg_npz"],
        paths["holdout_resnet_tuned_eeg_ecg_report"],
        paths["val_resnet_tuned_eeg_ecg_report"],
        paths["hpo_resnet_tuned_report"],
        paths["hpo_resnet_tuned_db"],
    ]))


def _load_json(path, label):
    try:
        with path.open(encoding="utf-8") as fh:
            report = json.load(fh)
    except (json.JSONDecodeError, UnicodeDecodeError, OSError) as exc:
        raise RuntimeError(
            f"train_tuned_resnet: corrupt {label} {path}: {exc}"
        ) from exc
    if not isinstance(report, dict):
        raise RuntimeError(
            f"train_tuned_resnet: corrupt {label} {path}: expected JSON object"
        )
    return report


def _check_identity(report, path, label, cfg, seed):
    expected = {
        "model": MODEL_TAG,
        "modality": cfg.PRIMARY_MODALITY,
        "seed": int(seed),
    }
    for key, value in expected.items():
        if report.get(key) != value:
            raise RuntimeError(
                f"train_tuned_resnet: mismatched {label} {path}: "
                f"{key}={report.get(key)!r}, expected {value!r}"
            )


def _validate_holdout_report(path, cfg, seed):
    report = _load_json(path, "holdout report")
    _check_identity(report, path, "holdout report", cfg, seed)
    if report.get("auc") is None:
        raise RuntimeError(
            f"train_tuned_resnet: mismatched holdout report {path}: missing auc"
        )
    if int(report.get("n_patients") or 0) <= 0:
        raise RuntimeError(
            f"train_tuned_resnet: mismatched holdout report {path}: no patients"
        )
    if not isinstance(report.get("best_params"), dict) or not report[
        "best_params"
    ]:
        raise RuntimeError(
            "train_tuned_resnet: mismatched holdout report "
            f"{path}: missing best_params"
        )
    return report


def _validate_val_report(path, cfg, seed):
    report = _load_json(path, "val report")
    _check_identity(report, path, "val report", cfg, seed)
    if report.get("n_folds") != int(cfg.N_FOLDS):
        raise RuntimeError(
            f"train_tuned_resnet: mismatched val report {path}: "
            f"n_folds={report.get('n_folds')!r}, expected {cfg.N_FOLDS}"
        )
    if not isinstance(report.get("folds"), dict) or not report["folds"]:
        raise RuntimeError(
            f"train_tuned_resnet: mismatched val report {path}: missing folds"
        )
    if not isinstance(report.get("best_params"), dict) or not report[
        "best_params"
    ]:
        raise RuntimeError(
            "train_tuned_resnet: mismatched val report "
            f"{path}: missing best_params"
        )
    return report


def _validate_search_log(path, cfg, seed):
    report = _load_json(path, "search log")
    _check_identity(report, path, "search log", cfg, seed)
    if report.get("status") != "complete":
        raise RuntimeError(
            f"train_tuned_resnet: incomplete search log {path}: "
            f"status={report.get('status')!r}, expected 'complete'"
        )
    expected_trials = int(cfg.HPO_STUDIES["resnet"]["trials"])
    if report.get("n_trials") != expected_trials:
        raise RuntimeError(
            f"train_tuned_resnet: mismatched search log {path}: "
            f"n_trials={report.get('n_trials')!r}, expected {expected_trials}"
        )
    best = report.get("best_params")
    if not isinstance(best, dict) or any(
        key not in best for key in ("lr", "dropout", "weight_decay")
    ):
        raise RuntimeError(
            f"train_tuned_resnet: mismatched search log {path}: "
            "best_params missing lr/dropout/weight_decay"
        )
    return report


def _validate_npz(path):
    if not path.is_file() or path.stat().st_size <= 0:
        raise RuntimeError(
            f"train_tuned_resnet: corrupt npz {path}: empty or not a file"
        )
    if not zipfile.is_zipfile(path):
        raise RuntimeError(
            f"train_tuned_resnet: corrupt npz {path}: not a zip archive"
        )
    try:
        with zipfile.ZipFile(path) as zf:
            if zf.testzip() is not None:
                raise RuntimeError(
                    f"train_tuned_resnet: corrupt npz {path}: CRC check failed"
                )
            names = set(zf.namelist())
            missing = [
                f"{name}.npy"
                for name in ("patient_id", "outcome", "prob")
                if f"{name}.npy" not in names
            ]
            if missing:
                raise RuntimeError(
                    f"train_tuned_resnet: corrupt npz {path}: "
                    f"missing array(s) {missing}"
                )
    except (zipfile.BadZipFile, OSError) as exc:
        raise RuntimeError(
            f"train_tuned_resnet: corrupt npz {path}: {exc}"
        ) from exc


def _validate_study_db(path, cfg):
    if not path.is_file() or path.stat().st_size <= 0:
        raise RuntimeError(
            f"train_tuned_resnet: corrupt study DB {path}: empty or not a file"
        )
    with path.open("rb") as fh:
        if fh.read(16) != b"SQLite format 3\x00":
            raise RuntimeError(
                f"train_tuned_resnet: corrupt study DB {path}: "
                "not an SQLite database"
            )
    try:
        conn = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    except sqlite3.Error as exc:
        raise RuntimeError(
            f"train_tuned_resnet: corrupt study DB {path}: {exc}"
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
                f"train_tuned_resnet: corrupt study DB {path}: "
                "missing Optuna schema"
            )
        names = {row[0] for row in conn.execute(
            "SELECT study_name FROM studies"
        )}
        if STUDY_NAME not in names:
            raise RuntimeError(
                f"train_tuned_resnet: mismatched study DB {path}: "
                f"expected study {STUDY_NAME!r}, found {sorted(names)!r}"
            )
        n_trials = conn.execute("SELECT COUNT(*) FROM trials").fetchone()[0]
        if int(n_trials) <= 0:
            raise RuntimeError(
                f"train_tuned_resnet: mismatched study DB {path}: "
                f"study {STUDY_NAME!r} has no trials"
            )
    except sqlite3.Error as exc:
        raise RuntimeError(
            f"train_tuned_resnet: corrupt study DB {path}: {exc}"
        ) from exc
    finally:
        conn.close()


def _validate_existing(cfg, seed, paths):
    existing = [p for p in paths if p.exists()]
    if not existing:
        return False
    if len(existing) != len(paths):
        missing = [p for p in paths if not p.exists()]
        raise RuntimeError(
            "train_tuned_resnet: incomplete existing B2 tuned ResNet state: "
            "missing " + ", ".join(str(p) for p in missing)
        )
    if not skip_if_valid(paths, label="train_tuned_resnet"):
        raise RuntimeError(
            "train_tuned_resnet: incomplete/corrupt existing B2 tuned ResNet "
            "artifacts: " + ", ".join(str(p) for p in paths)
        )
    (
        holdout_npz,
        val_npz,
        holdout_report,
        val_report,
        search_log,
        study_db,
    ) = paths
    hold = _validate_holdout_report(holdout_report, cfg, seed)
    val = _validate_val_report(val_report, cfg, seed)
    log = _validate_search_log(search_log, cfg, seed)
    _validate_npz(holdout_npz)
    _validate_npz(val_npz)
    _validate_study_db(study_db, cfg)
    if not (hold["best_params"] == val["best_params"] == log["best_params"]):
        raise RuntimeError(
            "train_tuned_resnet: mismatched best_params across holdout report, "
            f"val report and search log ({holdout_report}, {val_report}, "
            f"{search_log})"
        )
    return True


def _command(cfg, args):
    cmd = ["--device", args.device]
    if args.seed != cfg.SEED:
        cmd.extend(["--seed", str(args.seed)])
    return cmd


def main(argv=None) -> int:
    cfg = setup_source_runtime()
    parser = make_parser(
        "Train/evaluate the tuned multimodal 1-D ResNet arm (Approach-B v2 "
        "defaults; README B2 combined study/refit/holdout command)."
    )
    args = parser.parse_args(argv)
    if cfg is None:
        print(
            "train_tuned_resnet: config_approach_b_v2 not available",
            file=sys.stderr,
        )
        return 1

    script = SOURCE_LIB / "run_tuned_resnet.py"
    cmd_args = _command(cfg, args)

    if args.dry_run:
        return run_python_file(script, cmd_args, dry_run=True)

    paths = _expected_paths(cfg, args.seed)
    try:
        exists = _validate_existing(cfg, args.seed, paths)
    except RuntimeError as exc:
        print(str(exc), file=sys.stderr)
        return 1

    if exists and not args.force:
        print(
            "train_tuned_resnet: reusing valid Approach-B v2 tuned ResNet "
            f"artifacts ({len(paths)} files); use --force to rerun"
        )
        return 0

    return run_python_file(script, cmd_args, dry_run=False)


if __name__ == "__main__":
    raise SystemExit(main())
