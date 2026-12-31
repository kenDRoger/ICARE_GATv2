#!/usr/bin/env python3
from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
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
)


def _is_number(value) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def _is_int(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _validate_existing_report(path, expected, cfg, seed, label):
    path = Path(path)
    if not path.exists():
        return False
    if not path.is_file():
        raise RuntimeError(f"{label}: corrupt report is not a file: {path}")
    try:
        with path.open(encoding="utf-8") as fh:
            body = json.load(fh)
    except (json.JSONDecodeError, UnicodeDecodeError, OSError) as exc:
        raise RuntimeError(f"{label}: corrupt report {path}: {exc}") from exc
    if not isinstance(body, dict):
        raise RuntimeError(
            f"{label}: corrupt report {path}: expected a JSON object"
        )

    n_repeats = int(cfg.REPEATED_CV_REPEATS)
    n_splits = int(cfg.REPEATED_CV_FOLDS)
    expected_fields = {
        "model": expected["model"],
        "modality": expected["modality"],
        "seed": int(seed),
        "n_repeats": n_repeats,
        "n_splits": n_splits,
        "n_folds": n_repeats * n_splits,
    }
    bad = {
        key: (body.get(key), value)
        for key, value in expected_fields.items()
        if body.get(key) != value
    }
    if bad:
        raise RuntimeError(
            f"{label}: mismatched report {path}: " + json.dumps(bad, sort_keys=True)
        )
    if not _is_int(body.get("n_patients")) or body["n_patients"] <= 0:
        raise RuntimeError(
            f"{label}: mismatched report {path}: invalid n_patients"
        )
    for key in ("mean_auc", "sd_across_repeats", "sd_across_folds"):
        if not _is_number(body.get(key)):
            raise RuntimeError(
                f"{label}: corrupt report {path}: invalid {key}"
            )
    fold_aucs = body.get("fold_aucs")
    if (
        not isinstance(fold_aucs, list)
        or len(fold_aucs) != expected_fields["n_folds"]
        or not all(_is_number(x) for x in fold_aucs)
    ):
        raise RuntimeError(
            f"{label}: corrupt report {path}: invalid fold_aucs"
        )
    repeat_means = body.get("repeat_means")
    if (
        not isinstance(repeat_means, list)
        or len(repeat_means) != n_repeats
        or not all(_is_number(x) for x in repeat_means)
    ):
        raise RuntimeError(
            f"{label}: corrupt report {path}: invalid repeat_means"
        )
    return True


def _selected_gat_code(cfg, args):
    return f"""\
import run_experiments as rx
import features.parquet_loader as pl
from graph.fold_graphs import plan_patients

args = rx._parse_args([
    '--model', 'gat',
    '--modality', 'eeg_ecg',
    '--seed', {str(int(args.seed))!r},
    '--late-window',
    '--jobs', {str(int(cfg.JOBS))!r},
    '--device', {args.device!r},
])
args.device = rx._resolve_device(None if args.device == 'auto' else args.device)
md = rx.load_patient_outcomes()
plan = rx.build_plan(md, n_splits=args.n_folds)
sub = pl.load_features(strict=True, reference_patients=plan.cv_pool_patients)
sub = sub[sub['Patient_ID'].isin(plan_patients(plan))]
store = rx.precompute_plan_te(plan, jobs=args.jobs)
rep = rx.run_repeated_cv(args, plan, sub, store)
print('SELECTED_REPEATED_DONE', rep['mean_auc'], rep['sd_across_repeats'], rep['sd_across_folds'], flush=True)
"""


def _default_gat_code(cfg, args):
    return f"""\
import run_experiments as rx
import train_default_gat as td

seed = {int(args.seed)!r}
device = rx._resolve_device(None if {args.device!r} == 'auto' else {args.device!r})
df, validity = td.load_feature_table(td.PARQUET_FILE)
df = df.sort_values(['Patient_ID', 'Window', 'Clip']).reset_index(drop=True)
validity = validity.sort_values(['Patient_ID', 'Window', 'Clip']).reset_index(drop=True)
nfm = td.build_node_features(df, modality='eeg_ecg', validity=validity, relative=True, delta_features=False)
td_plan, patient_df = td.make_patient_cv_plan(df, holdout_fraction={float(cfg.HOLDOUT_FRACTION)!r}, n_folds={int(cfg.N_FOLDS)!r}, seed=seed)
graphs, dstore = td.build_graphs(td_plan, modality='eeg_ecg', graph_mode='te', jobs={int(cfg.JOBS)!r}, n_nodes=nfm.n_nodes)
drep = td.run_repeated_cv(dstore, nfm, patient_df, seed=seed, device=device)
print('DEFAULT_REPEATED_DONE', drep['mean_auc'], drep['sd_across_repeats'], drep['sd_across_folds'], flush=True)
"""


def _steps(cfg, args):
    paths = cfg.artifact_paths(args.seed)
    jobs = int(cfg.DIAGNOSTIC_DEFAULTS["repeated_cv"]["modality_repeated_cv_jobs"])
    return [
        {
            "label": "selected GAT repeated CV",
            "kind": "inline",
            "code": _selected_gat_code(cfg, args),
            "display": (
                "<python -c selected GAT repeated CV via "
                "run_experiments.run_repeated_cv>"
            ),
            "artifacts": [
                (paths["repeated_cv_gat"], {"model": "gat", "modality": "eeg_ecg"})
            ],
        },
        {
            "label": "default GAT repeated CV",
            "kind": "inline",
            "code": _default_gat_code(cfg, args),
            "display": (
                "<python -c default GAT repeated CV via "
                "train_default_gat.run_repeated_cv>"
            ),
            "artifacts": [
                (
                    paths["repeated_cv_default_gat"],
                    {"model": "gat_default", "modality": "eeg_ecg"},
                )
            ],
        },
        {
            "label": "untuned RF repeated CV",
            "kind": "script",
            "script": cfg.LIB_DIR / "run_repeated_cv_rf.py",
            "cmd_args": ["--seed", str(args.seed)],
            "artifacts": [
                (paths["repeated_cv_rf"], {"model": "rf", "modality": "eeg_ecg"})
            ],
        },
        {
            "label": "tuned RF repeated CV",
            "kind": "script",
            "script": cfg.LIB_DIR / "scripts" / "run_repeated_cv_rf_tuned.py",
            "cmd_args": ["--seed", str(args.seed)],
            "artifacts": [
                (
                    paths["repeated_cv_rf_tuned"],
                    {"model": "rf_tuned", "modality": "eeg_ecg"},
                )
            ],
        },
        {
            "label": "untuned ResNet repeated CV",
            "kind": "script",
            "script": cfg.LIB_DIR / "run_repeated_cv_resnet_untuned.py",
            "cmd_args": [
                "--seed", str(args.seed),
                "--device", str(args.device),
            ],
            "artifacts": [
                (
                    paths["repeated_cv_resnet"],
                    {"model": "resnet", "modality": "eeg_ecg"},
                )
            ],
            "checkpoint_path": (
                paths["repeated_cv_resnet"].parent
                / f"repeated_cv_resnet_s{int(args.seed)}_checkpoint.json"
            ),
            "force_backup_paths": [
                paths["repeated_cv_resnet"],
                paths["repeated_cv_resnet"].parent
                / f"repeated_cv_resnet_s{int(args.seed)}_checkpoint.json",
            ],
        },
        {
            "label": "tuned ResNet repeated CV",
            "kind": "script",
            "script": cfg.LIB_DIR / "run_repeated_cv_resnet.py",
            "cmd_args": [
                "--seed", str(args.seed),
                "--device", str(args.device),
            ],
            "artifacts": [
                (
                    paths["repeated_cv_resnet_tuned"],
                    {"model": "resnet_tuned", "modality": "eeg_ecg"},
                )
            ],
        },
        {
            "label": "single-modality GAT repeated CV",
            "kind": "script",
            "script": cfg.LIB_DIR / "run_repeated_cv_modality.py",
            "cmd_args": [
                "--modality", "eeg", "ecg",
                "--seed", str(args.seed),
                "--jobs", str(jobs),
            ],
            "modality_args_base": ["--seed", str(args.seed), "--jobs", str(jobs)],
            "artifacts": [
                (paths["repeated_cv_eeg"], {"model": "gat_eeg", "modality": "eeg"}),
                (paths["repeated_cv_ecg"], {"model": "gat_ecg", "modality": "ecg"}),
            ],
        },
    ]


def _display_step(step, force=False):
    if step["kind"] == "inline":
        text = f"{step['label']}: {step['display']}"
    else:
        text = f"{step['label']}: {step['script']} " + " ".join(step["cmd_args"])
    if force and step.get("force_backup_paths"):
        names = ", ".join(Path(p).name for p in step["force_backup_paths"])
        text += (
            f" [force: backup existing {names} before run; "
            "restore on failure, cleanup on success]"
        )
    return text


def _validate_untuned_resnet_checkpoint(cfg, path, seed, label):
    path = Path(path)
    code = f"""\
import json
from pathlib import Path
import repeated_cv
import run_experiments as rx
import run_repeated_cv_resnet_untuned as ur

seed = {int(seed)!r}
path = Path({str(path)!r})
try:
    state = json.loads(path.read_text(encoding='utf-8'))
except Exception as exc:
    raise SystemExit(
        f'checkpoint is unreadable; refusing to overwrite: {{path}}: {{exc}}'
    )
md = rx.load_patient_outcomes()
rep = repeated_cv.build_repeated_plan(
    md['patient_id'], md['outcome_label'],
    n_repeats=ur.N_REPEATS, n_splits=ur.N_SPLITS, seed=int(seed))
ur._validate_checkpoint(state, rep, seed)
"""
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(cfg.PROJECT_ROOT),
        env=os.environ.copy(),
    )
    if result.returncode != 0:
        raise RuntimeError(
            f"{label}: corrupt or mismatched checkpoint {path}"
        )


def _restore_managed(managed, existing_before, moved, backup_dir):
    try:
        for path in managed:
            if path in existing_before:
                continue
            if path.exists():
                if path.is_dir():
                    shutil.rmtree(path)
                else:
                    path.unlink()
        for src, backup in moved:
            if src.exists():
                if src.is_dir():
                    shutil.rmtree(src)
                else:
                    src.unlink()
            shutil.move(str(backup), str(src))
    except Exception as exc:
        raise RuntimeError(
            "failed to restore previous untuned ResNet artifacts; "
            f"backups kept at {backup_dir}: {exc}"
        ) from exc


def _run_forced_with_backup(step, cfg, args):
    managed = [Path(p) for p in step["force_backup_paths"]]
    existing_before = {p for p in managed if p.exists()}
    if not existing_before:
        return _run_step(step, cfg)

    backup_dir = Path(tempfile.mkdtemp(
        prefix=f"repeated_cv_all_models_s{int(args.seed)}_backup_"
    ))
    moved = []
    try:
        for path in sorted(existing_before):
            backup = backup_dir / path.name
            shutil.move(str(path), str(backup))
            moved.append((path, backup))
    except BaseException:
        try:
            _restore_managed(managed, existing_before, moved, backup_dir)
        except RuntimeError as exc:
            print(f"repeated_cv_all_models: {exc}", file=sys.stderr)
        else:
            shutil.rmtree(backup_dir, ignore_errors=True)
        raise

    try:
        code = _run_step(step, cfg)
    except BaseException:
        try:
            _restore_managed(managed, existing_before, moved, backup_dir)
        except RuntimeError as exc:
            print(f"repeated_cv_all_models: {exc}", file=sys.stderr)
        else:
            shutil.rmtree(backup_dir, ignore_errors=True)
        raise

    if code != 0:
        try:
            _restore_managed(managed, existing_before, moved, backup_dir)
        except RuntimeError as exc:
            print(f"repeated_cv_all_models: {exc}", file=sys.stderr)
            return 1
        shutil.rmtree(backup_dir, ignore_errors=True)
        return code

    try:
        for path, expected in step["artifacts"]:
            if not _validate_existing_report(
                path, expected, cfg, args.seed, step["label"]
            ):
                raise RuntimeError(
                    f"{step['label']}: fresh run produced no valid report {path}"
                )
    except RuntimeError as exc:
        print(
            f"repeated_cv_all_models: {exc}; restoring previous artifacts",
            file=sys.stderr,
        )
        try:
            _restore_managed(managed, existing_before, moved, backup_dir)
        except RuntimeError as restore_exc:
            print(f"repeated_cv_all_models: {restore_exc}", file=sys.stderr)
            return 1
        shutil.rmtree(backup_dir, ignore_errors=True)
        return 1

    shutil.rmtree(backup_dir, ignore_errors=True)
    return 0


def _run_step(step, cfg):
    if step["kind"] == "inline":
        env = os.environ.copy()
        return subprocess.run(
            [sys.executable, "-c", step["code"]],
            cwd=str(cfg.PROJECT_ROOT),
            env=env,
        ).returncode
    return run_python_file(step["script"], step["cmd_args"], dry_run=False)


def main(argv=None) -> int:
    cfg = setup_source_runtime()
    parser = make_parser(
        "Run Approach-B v2 repeated 5x5 CV for all reported arms "
        "(no-argument B2 defaults; reuses valid reports unless --force)."
    )
    args = parser.parse_args(argv)
    if cfg is None:
        print(
            "repeated_cv_all_models: config_approach_b_v2 not available",
            file=sys.stderr,
        )
        return 1

    steps = _steps(cfg, args)

    if args.dry_run:
        print_dry_plan(
            "repeated_cv_all_models Approach-B v2",
            [
                f"seed={args.seed} device={args.device} force={args.force}",
                *[_display_step(step, args.force) for step in steps],
            ],
        )
        return 0

    try:
        for step in steps:
            for path, expected in step["artifacts"]:
                _validate_existing_report(
                    path, expected, cfg, args.seed, step["label"]
                )
            checkpoint = step.get("checkpoint_path")
            if checkpoint is not None and Path(checkpoint).exists():
                _validate_untuned_resnet_checkpoint(
                    cfg, checkpoint, args.seed, step["label"]
                )
    except RuntimeError as exc:
        print(f"repeated_cv_all_models: {exc}", file=sys.stderr)
        return 1

    for step in steps:
        existing = []
        missing = []
        for path, expected in step["artifacts"]:
            present = _validate_existing_report(
                path, expected, cfg, args.seed, step["label"]
            )
            existing.append(present)
            if not present:
                missing.append((path, expected))

        label = step["label"]
        if not args.force and not missing:
            print(
                f"repeated_cv_all_models: reusing valid {label} report(s) "
                f"({', '.join(str(p) for p, _ in step['artifacts'])}); "
                "use --force to rerun"
            )
            continue

        if step.get("modality_args_base") is not None:
            if args.force:
                run_modalities = ("eeg", "ecg")
            else:
                run_modalities = tuple(
                    expected["modality"] for _, expected in missing
                )
            step_args = [
                "--modality", *run_modalities,
                *step["modality_args_base"],
            ]
            try:
                code = run_python_file(step["script"], step_args, dry_run=False)
            except FileNotFoundError as exc:
                print(f"repeated_cv_all_models: {exc}", file=sys.stderr)
                return 1
        else:
            try:
                if args.force and step.get("force_backup_paths"):
                    code = _run_forced_with_backup(step, cfg, args)
                else:
                    code = _run_step(step, cfg)
            except (FileNotFoundError, RuntimeError) as exc:
                print(f"repeated_cv_all_models: {exc}", file=sys.stderr)
                return 1

        if code != 0:
            print(
                f"repeated_cv_all_models: {label} exited {code}; stopping",
                file=sys.stderr,
            )
            return code
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
