#!/usr/bin/env python3
from __future__ import annotations

import shlex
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


def _display(cfg, path):
    try:
        return str(Path(path).resolve().relative_to(cfg.PROJECT_ROOT.resolve()))
    except ValueError:
        return str(path)


def _build_commands(cfg, args, artifacts):
    model = cfg.INTERPRET_DEFAULTS["model"]
    modality = cfg.INTERPRET_DEFAULTS["modality"]
    jobs = cfg.INTERPRET_DEFAULTS["jobs"]
    provided_device = args.device
    calibration_method = cfg.EVAL_DEFAULTS.get("calibration_method", "rank")
    calibration_output = (
        cfg.REPORTS_DIR
        / f"eval_{model}_{modality}_s{args.seed}__{calibration_method}calib.json"
    )

    calibration_args = [
        "--model", model,
        "--modality", modality,
        "--seed", str(args.seed),
    ]

    interpret_args = [
        "--model", model,
        "--modality", modality,
        "--seed", str(args.seed),
        "--jobs", str(jobs),
    ]
    if provided_device is not None:
        interpret_args += ["--device", provided_device]

    recompute_device = (
        provided_device
        if provided_device is not None
        else cfg.INTERPRET_DEFAULTS.get("device", cfg.DEVICE)
    )
    recompute_args = [
        "--device", recompute_device,
        "--jobs", str(jobs),
    ]

    attribution_args = [
        "--device", "cuda" if provided_device is None else provided_device,
    ]

    return [
        (
            "calibration.py",
            cfg.LIB_DIR / "calibration.py",
            calibration_args,
            [calibration_output],
        ),
        (
            "explainable.run",
            cfg.LIB_DIR / "explainable" / "run.py",
            [],
            [
                artifacts["occlusion_gat_eeg_ecg"],
                artifacts["occlusion_edges_gat_eeg_ecg"],
            ],
        ),
        (
            "explainable.edge_attention",
            cfg.LIB_DIR / "explainable" / "edge_attention.py",
            [],
            [artifacts["edge_attention_means"]],
        ),
        (
            "explainable.attention_arms",
            cfg.LIB_DIR / "explainable" / "attention_arms.py",
            [],
            [artifacts["attention_arms"]],
        ),
        (
            "interpret.py",
            cfg.LIB_DIR / "interpret.py",
            interpret_args,
            [artifacts["interpret_gat_eeg_ecg"]],
        ),
        (
            "recompute_reclassification.py",
            cfg.LIB_DIR / "recompute_reclassification.py",
            recompute_args,
            [artifacts["reclassification"]],
        ),
        (
            "attribution_eeg_only.py",
            cfg.LIB_DIR / "attribution_eeg_only.py",
            attribution_args,
            [artifacts["attribution_eeg_only"]],
        ),
        (
            "explainable.ecg_features",
            cfg.LIB_DIR / "explainable" / "ecg_features.py",
            [],
            [artifacts["ecg_feature_occlusion"]],
        ),
    ]


def main(argv=None) -> int:
    cfg = setup_source_runtime()
    parser = make_parser(
        "Run Approach-B v2 calibration and interpretability commands under "
        "source/lib (fail-fast; reuses valid B2 artifacts unless --force)."
    )
    parser.set_defaults(device=None)
    args = parser.parse_args(argv)

    if cfg is None:
        print("10_interpret: config_approach_b_v2 not available", file=sys.stderr)
        return 1

    if args.seed != cfg.SEED:
        print(
            f"10_interpret: --seed {args.seed} is not supported: the copied "
            f"explainable.* modules and recompute_reclassification.py always "
            f"use fixed seed {cfg.SEED}; only --seed {cfg.SEED} is supported",
            file=sys.stderr,
        )
        return 2

    artifacts = cfg.artifact_paths(args.seed)
    commands = _build_commands(cfg, args, artifacts)

    if args.dry_run:
        print_dry_plan(
            "10_interpret Approach-B v2",
            [
                f"{label}: {_display(cfg, script)} {shlex.join(child_args)}".rstrip()
                for label, script, child_args, _ in commands
            ],
        )
        return 0

    reuse = []
    if not args.force:
        for label, _, _, expected in commands:
            try:
                valid = all(
                    skip_if_valid([path], label="10_interpret")
                    for path in expected
                )
            except RuntimeError as exc:
                print(f"10_interpret: {exc}", file=sys.stderr)
                return 1
            reuse.append(valid)
    else:
        reuse = [False] * len(commands)

    for (label, script, child_args, _), can_skip in zip(commands, reuse):
        if can_skip:
            print(
                f"10_interpret: reusing valid artifacts for {label} "
                "(use --force to rerun)"
            )
            continue
        try:
            code = run_python_file(script, child_args)
        except FileNotFoundError as exc:
            print(f"10_interpret: {exc}", file=sys.stderr)
            return 1
        if code != 0:
            print(
                f"10_interpret: {label} exited {code}; stopping",
                file=sys.stderr,
            )
            return code
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
