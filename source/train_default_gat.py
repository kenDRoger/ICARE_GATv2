#!/usr/bin/env python3
from __future__ import annotations

import json
import os
import shutil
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


def _final_artifacts(cfg, seed):
    paths = cfg.artifact_paths(seed)
    return list(dict.fromkeys([
        paths["cv_default_gat"],
        paths["holdout_default_gat_report"],
        paths["holdout_default_gat_npz"],
        paths["oof_default_gat_npz"],
        paths["model_default_gat_final"],
    ]))


def _fold_candidates(cfg, seed):
    reports = cfg.REPORTS_DIR
    models = cfg.MODELS_DIR
    predictions = cfg.PREDICTIONS_DIR
    candidates = []
    for n in range(1, int(cfg.N_FOLDS) + 1):
        candidates.extend([
            reports / f"gat_default_fold{n}_history_s{seed}.json",
            reports / f"gat_default_fold{n}_checkpoint_s{seed}.json",
            predictions / f"gat_default_fold{n}_val_s{seed}.npz",
            models / f"gat_default_eeg_ecg_fold{n:02d}_s{seed}.pt",
        ])
    return candidates


def _fold_artifacts(cfg, seed):
    return [p for p in _fold_candidates(cfg, seed) if p.exists()]


def _managed_artifacts(cfg, seed):
    return list(dict.fromkeys(
        _final_artifacts(cfg, seed) + _fold_candidates(cfg, seed)
    ))


def _validate_report(path, cfg, seed):
    if not path.is_file():
        raise RuntimeError(f"train_default_gat: corrupt report is not a file: {path}")
    try:
        with path.open(encoding="utf-8") as fh:
            report = json.load(fh)
    except (json.JSONDecodeError, UnicodeDecodeError, OSError) as exc:
        raise RuntimeError(
            f"train_default_gat: corrupt B2 report {path}: {exc}"
        ) from exc
    if not isinstance(report, dict):
        raise RuntimeError(
            f"train_default_gat: corrupt B2 report {path}: expected JSON object"
        )
    expected = {
        "experiment": "default_gat_no_hpo",
        "seed": int(seed),
        "n_folds": int(cfg.N_FOLDS),
    }
    for key, value in expected.items():
        if report.get(key) != value:
            raise RuntimeError(
                f"train_default_gat: mismatched B2 report {path}: "
                f"{key}={report.get(key)!r}, expected {value!r}"
            )
    folds = report.get("folds")
    if not isinstance(folds, list) or len(folds) != int(cfg.N_FOLDS):
        raise RuntimeError(
            f"train_default_gat: corrupt B2 report {path}: expected "
            f"{cfg.N_FOLDS} fold entries"
        )
    for key in ("oof_metrics", "holdout_metrics"):
        if not isinstance(report.get(key), dict) or not report[key]:
            raise RuntimeError(
                f"train_default_gat: corrupt B2 report {path}: missing {key}"
            )


def _validate_npz(path, label):
    if not path.is_file():
        raise RuntimeError(
            f"train_default_gat: corrupt {label} is not a file: {path}"
        )
    try:
        import numpy as np
        with np.load(path, allow_pickle=False) as data:
            files = set(data.files)
            missing = {"patient_id", "outcome", "prob"} - files
            if missing:
                raise ValueError(f"missing arrays {sorted(missing)}")
            lengths = {len(data[key]) for key in ("patient_id", "outcome", "prob")}
            if len(lengths) != 1 or next(iter(lengths)) <= 0:
                raise ValueError("empty or mismatched prediction arrays")
            if not np.all(np.isfinite(data["prob"].astype(float))):
                raise ValueError("non-finite probabilities")
    except Exception as exc:
        raise RuntimeError(
            f"train_default_gat: corrupt {label} {path}: {exc}"
        ) from exc


def _validate_model(path):
    if not path.is_file() or path.stat().st_size <= 0:
        raise RuntimeError(
            f"train_default_gat: corrupt final model artifact: {path}"
        )


def _validate_final(cfg, seed, expected):
    if not skip_if_valid(expected, force=False, label="train_default_gat"):
        raise RuntimeError(
            "train_default_gat: incomplete/corrupt existing B2 artifacts: "
            + ", ".join(str(p) for p in expected)
        )
    paths = cfg.artifact_paths(seed)
    _validate_report(paths["cv_default_gat"], cfg, seed)
    _validate_npz(paths["holdout_default_gat_npz"], "holdout predictions")
    _validate_npz(paths["oof_default_gat_npz"], "OOF predictions")
    _validate_model(paths["model_default_gat_final"])


def _command(cfg, args, resume):
    cmd = []
    if resume:
        cmd.append("--resume")
    cmd.extend(["--jobs", str(cfg.JOBS)])
    if args.seed != cfg.SEED:
        cmd.extend(["--seed", str(args.seed)])
    if args.device != cfg.DEVICE:
        cmd.extend(["--device", args.device])
    return cmd


def _backup_dir_for(cfg, seed):
    cfg.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    return Path(tempfile.mkdtemp(
        prefix=f".train_default_gat_force_s{seed}_",
        dir=str(cfg.RESULTS_DIR),
    ))


def _backup_artifacts(cfg, seed, paths):
    existing = [p for p in paths if p.exists()]
    if not existing:
        return None, []
    for p in existing:
        if not p.is_file():
            raise RuntimeError(
                f"train_default_gat: existing artifact is not a file: {p}"
            )
    backup_dir = _backup_dir_for(cfg, seed)
    moved = []
    try:
        for p in existing:
            try:
                rel = p.resolve().relative_to(cfg.PROJECT_ROOT.resolve())
            except ValueError:
                rel = Path(p.name)
            dest = backup_dir / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            os.replace(p, dest)
            moved.append((p, dest))
    except BaseException:
        for target, dest in reversed(moved):
            if dest.exists():
                target.parent.mkdir(parents=True, exist_ok=True)
                os.replace(dest, target)
        shutil.rmtree(backup_dir, ignore_errors=True)
        raise
    return backup_dir, moved


def _restore_artifacts(backup_dir, moved, managed):
    original = {target for target, _ in moved}
    errors = []
    for p in managed:
        if p not in original and p.exists():
            try:
                if p.is_file():
                    p.unlink()
            except OSError as exc:
                errors.append(f"could not remove new artifact {p}: {exc}")
    for target, dest in moved:
        if not dest.exists():
            errors.append(f"backup copy missing for {target}: {dest}")
            continue
        try:
            target.parent.mkdir(parents=True, exist_ok=True)
            os.replace(dest, target)
        except OSError as exc:
            errors.append(f"could not restore {target}: {exc}")
    if errors:
        raise RuntimeError(
            "train_default_gat: failed to restore forced-run backups; "
            f"backup retained at {backup_dir}: " + "; ".join(errors)
        )
    if backup_dir is not None and backup_dir.exists():
        try:
            shutil.rmtree(backup_dir)
        except OSError as exc:
            print(
                "train_default_gat: warning: could not clean restored backup "
                f"{backup_dir}: {exc}",
                file=sys.stderr,
            )


def _cleanup_backup(backup_dir):
    if backup_dir is not None and backup_dir.exists():
        shutil.rmtree(backup_dir)


def main(argv=None) -> int:
    cfg = setup_source_runtime()
    parser = make_parser(
        "Train the default multimodal GAT arm for Approach-B v2 "
        "(no-argument defaults; reuses valid existing artifacts)."
    )
    args = parser.parse_args(argv)
    if cfg is None:
        print(
            "train_default_gat: config_approach_b_v2 not available",
            file=sys.stderr,
        )
        return 1

    script = SOURCE_LIB / "train_default_gat.py"
    expected = _final_artifacts(cfg, args.seed)
    present = [p for p in expected if p.exists()]
    all_final = len(present) == len(expected)
    fold_state = _fold_artifacts(cfg, args.seed)
    resume = bool(fold_state) and not all_final and not args.force
    cmd_args = _command(cfg, args, resume)
    managed = _managed_artifacts(cfg, args.seed)
    existing_managed = [p for p in managed if p.exists()]

    preflight = (not args.dry_run) or args.force
    if preflight:
        if present and not all_final:
            missing = [p for p in expected if not p.exists()]
            print(
                "train_default_gat: incomplete existing B2 state; missing: "
                + ", ".join(str(p) for p in missing),
                file=sys.stderr,
            )
            return 1
        if all_final:
            try:
                _validate_final(cfg, args.seed, expected)
            except (RuntimeError, OSError) as exc:
                print(str(exc), file=sys.stderr)
                return 1
            if not args.force and not args.dry_run:
                print(
                    "train_default_gat: reusing valid Approach-B v2 artifacts "
                    f"({expected[0]}); use --force to rerun"
                )
                return 0

    if args.dry_run:
        plan = [
            f"report: {expected[0]}",
            f"final_model: {expected[-1]}",
            f"seed={args.seed} device={args.device} "
            f"jobs={cfg.JOBS} resume={resume} force={args.force}",
        ]
        if args.force and existing_managed:
            plan.append(
                f"backup: {len(existing_managed)} existing fold/final "
                f"artifact(s) under {cfg.RESULTS_DIR} before fresh run; "
                "restore on failure, clean on success"
            )
        print_dry_plan("train_default_gat Approach-B v2", plan)
        return run_python_file(script, cmd_args, dry_run=True)

    backup_dir = None
    moved = []
    if args.force and existing_managed:
        try:
            backup_dir, moved = _backup_artifacts(cfg, args.seed, managed)
        except (RuntimeError, OSError) as exc:
            print(f"train_default_gat: {exc}", file=sys.stderr)
            return 1

    try:
        code = run_python_file(script, cmd_args, dry_run=False)
    except BaseException as exc:
        if backup_dir is not None:
            try:
                _restore_artifacts(backup_dir, moved, managed)
            except BaseException as restore_exc:
                print(f"train_default_gat: {restore_exc}", file=sys.stderr)
        if isinstance(exc, Exception):
            print(f"train_default_gat: {exc}", file=sys.stderr)
            return 1
        raise

    if code != 0:
        if backup_dir is not None:
            try:
                _restore_artifacts(backup_dir, moved, managed)
            except BaseException as restore_exc:
                print(f"train_default_gat: {restore_exc}", file=sys.stderr)
        return code

    if backup_dir is not None:
        try:
            _cleanup_backup(backup_dir)
        except OSError as exc:
            print(
                "train_default_gat: warning: could not clean force backup "
                f"{backup_dir}: {exc}",
                file=sys.stderr,
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
