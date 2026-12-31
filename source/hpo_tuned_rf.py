#!/usr/bin/env python3
from __future__ import annotations

import json
import math
import os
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


def _display_out(cfg, output):
    try:
        return str(Path(output).resolve().relative_to(cfg.PROJECT_ROOT.resolve()))
    except ValueError:
        return str(output)


def _is_number(value):
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def _check_number(value, name):
    if not _is_number(value):
        raise RuntimeError(
            f"hpo_tuned_rf: corrupt existing report: {name} must be a finite number"
        )


def _check_existing(cfg, output, seed):
    if output.is_dir():
        raise RuntimeError(
            f"hpo_tuned_rf: corrupt existing output is a directory: {output}"
        )
    if not output.is_file():
        raise RuntimeError(
            f"hpo_tuned_rf: corrupt existing output is not a file: {output}"
        )
    if not skip_if_valid([output], force=False, label="hpo_tuned_rf"):
        raise RuntimeError(f"hpo_tuned_rf: corrupt existing output: {output}")
    try:
        with output.open(encoding="utf-8") as fh:
            data = json.load(fh)
    except (json.JSONDecodeError, UnicodeDecodeError, OSError) as exc:
        raise RuntimeError(
            f"hpo_tuned_rf: corrupt existing report {output}: {exc}"
        ) from exc
    if not isinstance(data, dict):
        raise RuntimeError(
            f"hpo_tuned_rf: corrupt existing report {output}: expected object"
        )

    required = (
        "tool", "model", "study_name", "seed", "n_trials", "n_folds",
        "best_params", "mean_auc", "std_auc", "fold_aucs",
        "untuned_baseline", "tuned_minus_untuned_cv_mean",
        "selection_rule", "objective", "budget_source", "search_space",
        "feature_scope", "design_rows", "design_columns",
    )
    missing = [key for key in required if key not in data]
    if missing:
        raise RuntimeError(
            f"hpo_tuned_rf: corrupt existing report {output}: "
            f"missing keys {', '.join(missing)}"
        )

    if data["tool"] != "rf_tuning" or data["model"] != "rf":
        raise RuntimeError(
            f"hpo_tuned_rf: mismatched existing report {output}: "
            f"tool={data['tool']!r} model={data['model']!r}"
        )
    if data["study_name"] != "rf_cv":
        raise RuntimeError(
            f"hpo_tuned_rf: mismatched existing report {output}: "
            f"study_name {data['study_name']!r} != 'rf_cv'"
        )
    if (not isinstance(data["seed"], int)
            or isinstance(data["seed"], bool)
            or data["seed"] != int(seed)):
        raise RuntimeError(
            f"hpo_tuned_rf: mismatched existing report {output}: "
            f"seed {data['seed']!r} != {seed}"
        )
    if (not isinstance(data["n_trials"], int)
            or isinstance(data["n_trials"], bool)
            or data["n_trials"] != int(cfg.RF_TRIALS)):
        raise RuntimeError(
            f"hpo_tuned_rf: mismatched existing report {output}: "
            f"n_trials {data['n_trials']!r} != {cfg.RF_TRIALS}"
        )
    if (not isinstance(data["n_folds"], int)
            or isinstance(data["n_folds"], bool)
            or data["n_folds"] != int(cfg.N_FOLDS)):
        raise RuntimeError(
            f"hpo_tuned_rf: mismatched existing report {output}: "
            f"n_folds {data['n_folds']!r} != {cfg.N_FOLDS}"
        )

    fold_aucs = data["fold_aucs"]
    expected_folds = {str(i) for i in range(1, int(cfg.N_FOLDS) + 1)}
    if not isinstance(fold_aucs, dict) or set(fold_aucs) != expected_folds:
        raise RuntimeError(
            f"hpo_tuned_rf: corrupt existing report {output}: "
            f"fold_aucs keys must be {sorted(expected_folds)}"
        )
    for key, value in fold_aucs.items():
        _check_number(value, f"fold_aucs[{key}]")
        if not 0.0 <= float(value) <= 1.0:
            raise RuntimeError(
                f"hpo_tuned_rf: corrupt existing report {output}: "
                f"fold_aucs[{key}] out of range"
            )
    _check_number(data["mean_auc"], "mean_auc")
    fold_mean = sum(float(v) for v in fold_aucs.values()) / len(fold_aucs)
    if abs(float(data["mean_auc"]) - fold_mean) > 1e-6:
        raise RuntimeError(
            f"hpo_tuned_rf: mismatched existing report {output}: "
            f"mean_auc {data['mean_auc']!r} != mean fold_aucs {fold_mean!r}"
        )
    _check_number(data["std_auc"], "std_auc")
    population_std = math.sqrt(
        sum((float(v) - fold_mean) ** 2 for v in fold_aucs.values())
        / len(fold_aucs)
    )
    if abs(float(data["std_auc"]) - population_std) > 1e-6:
        raise RuntimeError(
            f"hpo_tuned_rf: mismatched existing report {output}: "
            f"std_auc {data['std_auc']!r} != population std {population_std!r}"
        )

    best_params = data["best_params"]
    space = cfg.RF_TUNED_SEARCH_SPACE
    expected_params = set(space)
    if not isinstance(best_params, dict) or set(best_params) != expected_params:
        raise RuntimeError(
            f"hpo_tuned_rf: corrupt existing report {output}: "
            f"best_params keys must be {sorted(expected_params)}"
        )
    for key, spec in space.items():
        value = best_params[key]
        kind = spec.get("type")
        if kind == "categorical":
            choices = spec.get("choices", [])
            if isinstance(value, bool) or not any(
                type(value) is type(choice) and value == choice
                for choice in choices
            ):
                raise RuntimeError(
                    f"hpo_tuned_rf: corrupt existing report {output}: "
                    f"best_params[{key}]={value!r} not in {choices!r}"
                )
        elif kind == "int":
            if not isinstance(value, int) or isinstance(value, bool):
                raise RuntimeError(
                    f"hpo_tuned_rf: corrupt existing report {output}: "
                    f"best_params[{key}] must be an integer"
                )
            low, high = int(spec["low"]), int(spec["high"])
            step = spec.get("step")
            if not low <= value <= high:
                raise RuntimeError(
                    f"hpo_tuned_rf: corrupt existing report {output}: "
                    f"best_params[{key}]={value} outside [{low}, {high}]"
                )
            if step is not None and (value - low) % int(step) != 0:
                raise RuntimeError(
                    f"hpo_tuned_rf: corrupt existing report {output}: "
                    f"best_params[{key}]={value} violates step {step}"
                )
        elif kind == "float":
            _check_number(value, f"best_params[{key}]")
            low, high = float(spec["low"]), float(spec["high"])
            if not low <= float(value) <= high:
                raise RuntimeError(
                    f"hpo_tuned_rf: corrupt existing report {output}: "
                    f"best_params[{key}]={value} outside [{low}, {high}]"
                )
        else:
            raise RuntimeError(
                f"hpo_tuned_rf: unsupported search-space type {kind!r} for {key}"
            )

    if data["search_space"] != cfg.RF_TUNED_SEARCH_SPACE:
        raise RuntimeError(
            f"hpo_tuned_rf: mismatched existing report {output}: search_space"
        )
    baseline = data["untuned_baseline"]
    if not isinstance(baseline, dict):
        raise RuntimeError(
            f"hpo_tuned_rf: corrupt existing report {output}: bad untuned_baseline"
        )
    for key in ("holdout_auc", "cv_mean_auc"):
        if key not in baseline:
            raise RuntimeError(
                f"hpo_tuned_rf: corrupt existing report {output}: "
                f"untuned_baseline missing {key}"
            )
        _check_number(baseline[key], f"untuned_baseline[{key}]")
    if not isinstance(baseline.get("source"), str) or not baseline["source"]:
        raise RuntimeError(
            f"hpo_tuned_rf: corrupt existing report {output}: "
            "untuned_baseline.source must be non-empty text"
        )
    _check_number(
        data["tuned_minus_untuned_cv_mean"], "tuned_minus_untuned_cv_mean"
    )
    expected_delta = float(data["mean_auc"]) - float(baseline["cv_mean_auc"])
    if abs(float(data["tuned_minus_untuned_cv_mean"]) - expected_delta) > 1e-6:
        raise RuntimeError(
            f"hpo_tuned_rf: mismatched existing report {output}: "
            "tuned_minus_untuned_cv_mean"
        )
    for key in ("selection_rule", "objective", "budget_source"):
        if not isinstance(data[key], str) or not data[key].strip():
            raise RuntimeError(
                f"hpo_tuned_rf: corrupt existing report {output}: bad {key}"
            )
    expected_scope = "late_window_union" if cfg.LATE_WINDOW else "early_only"
    if data["feature_scope"] != expected_scope:
        raise RuntimeError(
            f"hpo_tuned_rf: mismatched existing report {output}: "
            f"feature_scope {data['feature_scope']!r} != {expected_scope!r}"
        )
    for key in ("design_rows", "design_columns"):
        if (not isinstance(data[key], int) or isinstance(data[key], bool)
                or data[key] <= 0):
            raise RuntimeError(
                f"hpo_tuned_rf: corrupt existing report {output}: "
                f"{key} must be a positive integer"
            )
    return True


def main(argv=None) -> int:
    cfg = setup_source_runtime()
    parser = make_parser(
        "Run the tuned Random Forest HPO study for Approach-B v2 "
        "(no-argument defaults; reuses valid existing reports)."
    )
    args = parser.parse_args(argv)

    if cfg is None:
        print("hpo_tuned_rf: config_approach_b_v2 not available", file=sys.stderr)
        return 1

    output = Path(cfg.artifact_paths(args.seed)["hpo_rf_tuned_report"])
    out_arg = _display_out(cfg, output)
    cmd_args = ["--out", out_arg, "--n-jobs", str(cfg.JOBS)]
    if args.seed != cfg.SEED:
        cmd_args.extend(["--seed", str(args.seed)])

    if args.dry_run:
        print_dry_plan(
            "hpo_tuned_rf Approach-B v2",
            [
                f"output: {output}",
                f"seed: {args.seed}",
                f"n_jobs: {cfg.JOBS}",
                f"device: {args.device} (not supported by rf_tuned CLI; ignored)",
                f"force: {args.force}",
            ],
        )
        return run_python_file(SOURCE_LIB / "rf_tuned.py", cmd_args, dry_run=True)

    if output.exists():
        try:
            valid = _check_existing(cfg, output, args.seed)
        except (RuntimeError, OSError) as exc:
            print(f"hpo_tuned_rf: {exc}", file=sys.stderr)
            return 1
        if not valid:
            print(
                f"hpo_tuned_rf: corrupt existing output: {output}",
                file=sys.stderr,
            )
            return 1
        if not args.force:
            print(
                f"hpo_tuned_rf: reusing valid Approach-B v2 report {output} "
                "(use --force to rerun)"
            )
            return 0

    backup = None
    if args.force and output.exists():
        fd, tmp = tempfile.mkstemp(
            prefix=f".{output.name}.",
            suffix=".bak",
            dir=str(output.parent),
        )
        os.close(fd)
        backup = Path(tmp)
        os.replace(output, backup)

    try:
        code = run_python_file(SOURCE_LIB / "rf_tuned.py", cmd_args, dry_run=False)
    except Exception as exc:
        if backup is not None and backup.exists():
            os.replace(backup, output)
        print(f"hpo_tuned_rf: {exc}", file=sys.stderr)
        return 1
    if code != 0:
        if backup is not None and backup.exists():
            os.replace(backup, output)
        return code
    if backup is not None and backup.exists():
        backup.unlink()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
