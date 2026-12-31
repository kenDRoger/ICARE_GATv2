#!/usr/bin/env python3
from __future__ import annotations

import json
import sqlite3
import sys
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


def _validate_report(path, cfg, seed):
    try:
        with path.open(encoding="utf-8") as fh:
            report = json.load(fh)
    except (json.JSONDecodeError, UnicodeDecodeError, OSError) as exc:
        raise RuntimeError(
            f"hpo_tuned_gat: corrupt CV report {path}: {exc}"
        ) from exc
    if not isinstance(report, dict):
        raise RuntimeError(
            f"hpo_tuned_gat: corrupt CV report {path}: expected JSON object"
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
                f"hpo_tuned_gat: mismatched CV report {path}: "
                f"{key}={report.get(key)!r}, expected {value!r}"
            )
    best_params = report.get("best_params")
    folds = report.get("folds")
    if not isinstance(best_params, dict) or not best_params:
        raise RuntimeError(
            f"hpo_tuned_gat: mismatched CV report {path}: missing best_params"
        )
    if not isinstance(folds, dict) or not folds:
        raise RuntimeError(
            f"hpo_tuned_gat: mismatched CV report {path}: missing folds"
        )


def _validate_study_db(path):
    if not path.is_file() or path.stat().st_size <= 0:
        raise RuntimeError(f"hpo_tuned_gat: corrupt study DB {path}: empty or not a file")
    with path.open("rb") as fh:
        if fh.read(16) != b"SQLite format 3\x00":
            raise RuntimeError(
                f"hpo_tuned_gat: corrupt study DB {path}: not an SQLite database"
            )
    try:
        conn = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    except sqlite3.Error as exc:
        raise RuntimeError(f"hpo_tuned_gat: corrupt study DB {path}: {exc}") from exc
    try:
        tables = {
            row[0]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            )
        }
        if not {"studies", "trials"}.issubset(tables):
            raise RuntimeError(
                f"hpo_tuned_gat: corrupt study DB {path}: missing Optuna schema"
            )
        names = {row[0] for row in conn.execute("SELECT study_name FROM studies")}
        if STUDY_NAME not in names:
            raise RuntimeError(
                f"hpo_tuned_gat: mismatched study DB {path}: "
                f"expected study {STUDY_NAME!r}, found {sorted(names)!r}"
            )
        n_trials = conn.execute("SELECT COUNT(*) FROM trials").fetchone()[0]
        if int(n_trials) <= 0:
            raise RuntimeError(
                f"hpo_tuned_gat: mismatched study DB {path}: "
                f"study {STUDY_NAME!r} has no trials"
            )
    except sqlite3.Error as exc:
        raise RuntimeError(f"hpo_tuned_gat: corrupt study DB {path}: {exc}") from exc
    finally:
        conn.close()


def _validate_existing(cfg, args, paths):
    report = paths["cv_gat_eeg_ecg"]
    study_db = paths["hpo_gat_study_db"]
    report_exists = report.exists()
    db_exists = study_db.exists()
    if not report_exists and not db_exists:
        return False
    if report_exists != db_exists:
        missing = study_db if report_exists else report
        raise RuntimeError(
            f"hpo_tuned_gat: incomplete existing B2 GAT state: missing {missing}"
        )
    if not skip_if_valid([report, study_db], label="hpo_tuned_gat"):
        raise RuntimeError(
            "hpo_tuned_gat: incomplete/corrupt existing B2 GAT artifacts: "
            f"{report}, {study_db}"
        )
    _validate_report(report, cfg, args.seed)
    _validate_study_db(study_db)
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
        "Run the tuned multimodal GAT Optuna CV study "
        "(Approach-B v2 defaults; README B2)."
    )
    args = parser.parse_args(argv)
    if cfg is None:
        print("hpo_tuned_gat: config_approach_b_v2 not available", file=sys.stderr)
        return 1

    script = cfg.LIB_DIR / "run_experiments.py"
    cmd_args = _command(cfg, args)
    paths = cfg.artifact_paths(args.seed)
    report = paths["cv_gat_eeg_ecg"]
    study_db = paths["hpo_gat_study_db"]

    if args.dry_run:
        print_dry_plan(
            "hpo_tuned_gat Approach-B v2",
            [
                f"cv_report: {report}",
                f"study_db: {study_db}",
                f"seed={args.seed} device={args.device} force={args.force}",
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
            "hpo_tuned_gat: reusing valid Approach-B v2 GAT artifacts "
            f"({report}, {study_db}); use --force to rerun"
        )
        return 0

    return run_python_file(script, cmd_args, dry_run=False)


if __name__ == "__main__":
    raise SystemExit(main())
