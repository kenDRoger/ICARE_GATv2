#!/usr/bin/env python3
from __future__ import annotations

import json
import os
import shutil
import sqlite3
import sys
import tempfile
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


def _validate_report(path, cfg, seed):
    try:
        with path.open(encoding="utf-8") as fh:
            report = json.load(fh)
    except (json.JSONDecodeError, UnicodeDecodeError, OSError) as exc:
        raise RuntimeError(
            f"hpo_tuned_resnet: corrupt HPO report {path}: {exc}"
        ) from exc
    if not isinstance(report, dict):
        raise RuntimeError(
            f"hpo_tuned_resnet: corrupt HPO report {path}: expected JSON object"
        )
    model_cfg = cfg.RESNET_TUNED_CONFIG
    expected = {
        "tool": "run_tuned_resnet",
        "model": model_cfg["model"],
        "modality": model_cfg["modality"],
        "seed": int(seed),
        "status": "complete",
        "n_trials": int(model_cfg["trials"]),
        "n_folds": int(model_cfg["folds"]),
    }
    for key, value in expected.items():
        if report.get(key) != value:
            raise RuntimeError(
                f"hpo_tuned_resnet: mismatched HPO report {path}: "
                f"{key}={report.get(key)!r}, expected {value!r}"
            )
    study = report.get("study")
    if not isinstance(study, dict):
        raise RuntimeError(
            f"hpo_tuned_resnet: corrupt HPO report {path}: missing study"
        )
    if study.get("name") != model_cfg["study_name"]:
        raise RuntimeError(
            f"hpo_tuned_resnet: mismatched HPO report {path}: "
            f"study.name={study.get('name')!r}, expected "
            f"{model_cfg['study_name']!r}"
        )
    best_params = report.get("best_params")
    if not isinstance(best_params, dict) or not best_params:
        raise RuntimeError(
            f"hpo_tuned_resnet: mismatched HPO report {path}: missing best_params"
        )
    if not isinstance(report.get("trials"), list) or not report["trials"]:
        raise RuntimeError(
            f"hpo_tuned_resnet: mismatched HPO report {path}: missing trials"
        )
    return report


def _validate_study_db(path, cfg):
    study_name = cfg.RESNET_TUNED_CONFIG["study_name"]
    if not path.is_file() or path.stat().st_size <= 0:
        raise RuntimeError(
            f"hpo_tuned_resnet: corrupt study DB {path}: empty or not a file"
        )
    with path.open("rb") as fh:
        if fh.read(16) != b"SQLite format 3\x00":
            raise RuntimeError(
                f"hpo_tuned_resnet: corrupt study DB {path}: not an SQLite database"
            )
    try:
        conn = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    except sqlite3.Error as exc:
        raise RuntimeError(
            f"hpo_tuned_resnet: corrupt study DB {path}: {exc}"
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
                f"hpo_tuned_resnet: corrupt study DB {path}: missing Optuna schema"
            )
        names = {row[0] for row in conn.execute("SELECT study_name FROM studies")}
        if study_name not in names:
            raise RuntimeError(
                f"hpo_tuned_resnet: mismatched study DB {path}: "
                f"expected study {study_name!r}, found {sorted(names)!r}"
            )
        row = conn.execute(
            "SELECT study_id FROM studies WHERE study_name = ?",
            (study_name,),
        ).fetchone()
        if row is None:
            raise RuntimeError(
                f"hpo_tuned_resnet: mismatched study DB {path}: "
                f"expected study {study_name!r} has no study id"
            )
        n_trials = conn.execute(
            "SELECT COUNT(*) FROM trials WHERE study_id = ?",
            (row[0],),
        ).fetchone()[0]
        if int(n_trials) <= 0:
            raise RuntimeError(
                f"hpo_tuned_resnet: mismatched study DB {path}: "
                f"study {study_name!r} has no trials"
            )
    except sqlite3.Error as exc:
        raise RuntimeError(
            f"hpo_tuned_resnet: corrupt study DB {path}: {exc}"
        ) from exc
    finally:
        conn.close()


def _validate_existing(cfg, args, paths):
    report = paths["hpo_resnet_tuned_report"]
    study_db = paths["hpo_resnet_tuned_db"]
    report_exists = report.exists()
    db_exists = study_db.exists()
    if not report_exists and not db_exists:
        return False
    if report_exists != db_exists:
        missing = study_db if report_exists else report
        raise RuntimeError(
            f"hpo_tuned_resnet: incomplete existing B2 ResNet HPO state: "
            f"missing {missing}"
        )
    if not skip_if_valid([report, study_db], label="hpo_tuned_resnet"):
        raise RuntimeError(
            "hpo_tuned_resnet: incomplete/corrupt existing B2 ResNet HPO "
            f"artifacts: {report}, {study_db}"
        )
    _validate_report(report, cfg, args.seed)
    _validate_study_db(study_db, cfg)
    return True


def _command(cfg, args):
    cmd = ["--device", args.device]
    if int(args.seed) != int(cfg.SEED):
        cmd.extend(["--seed", str(args.seed)])
    return cmd


def main(argv=None) -> int:
    cfg = setup_source_runtime()
    parser = make_parser(
        "Run the tuned 1-D ResNet Optuna CV study "
        "(Approach-B v2 defaults; README B2)."
    )
    args = parser.parse_args(argv)
    if cfg is None:
        print("hpo_tuned_resnet: config_approach_b_v2 not available", file=sys.stderr)
        return 1

    script = cfg.LIB_DIR / "run_tuned_resnet.py"
    cmd_args = _command(cfg, args)
    paths = cfg.artifact_paths(args.seed)
    report = paths["hpo_resnet_tuned_report"]
    study_db = paths["hpo_resnet_tuned_db"]

    if args.dry_run:
        print_dry_plan(
            "hpo_tuned_resnet Approach-B v2",
            [
                f"hpo_report: {report}",
                f"study_db: {study_db}",
                f"seed={args.seed} device={args.device} force={args.force}",
                f"trials={cfg.RESNET_TUNED_CONFIG['trials']} "
                f"grid={cfg.RESNET_GRID_FILE}",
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
            "hpo_tuned_resnet: reusing valid Approach-B v2 ResNet HPO "
            f"artifacts ({report}, {study_db}); use --force to rerun"
        )
        return 0

    backups = []
    if args.force:
        target_paths = [
            paths["holdout_resnet_tuned_eeg_ecg_npz"],
            paths["val_resnet_tuned_eeg_ecg_npz"],
            paths["holdout_resnet_tuned_eeg_ecg_report"],
            paths["val_resnet_tuned_eeg_ecg_report"],
            study_db,
        ]
        try:
            for original in target_paths:
                if not original.exists():
                    continue
                fd, tmp = tempfile.mkstemp(
                    prefix=f".{original.name}.",
                    suffix=".bak",
                    dir=str(original.parent),
                )
                os.close(fd)
                backup = Path(tmp)
                os.replace(original, backup)
                backups.append((original, backup))
        except OSError as exc:
            for original, backup in reversed(backups):
                if backup.exists() and not original.exists():
                    os.replace(backup, original)
            print(f"hpo_tuned_resnet: cannot back up existing artifacts: {exc}",
                  file=sys.stderr)
            return 1

    try:
        code = run_python_file(script, cmd_args, dry_run=False)
    except Exception as exc:
        code = 1
        print(f"hpo_tuned_resnet: {exc}", file=sys.stderr)

    if code != 0:
        for original, backup in reversed(backups):
            if backup.exists():
                os.replace(backup, original)
        return code

    for _, backup in backups:
        if backup.is_dir():
            shutil.rmtree(backup)
        elif backup.exists():
            backup.unlink()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
