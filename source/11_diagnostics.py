#!/usr/bin/env python3
from __future__ import annotations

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

DIAGNOSTIC_CHILDREN = (
    "repeated_cv_all_models.py",
    "topology_controls_gat.py",
    "ablation_gat_single_modalities.py",
)

ATTENTION_PATIENTS = ("0754", "0829", "0632", "0678")


def _display_script(path):
    try:
        return str(Path(path).resolve().relative_to(SOURCE_DIR.parent.resolve()))
    except ValueError:
        return str(path)


def _steps(cfg, args):
    tag = f"s{int(args.seed)}"
    paths = cfg.artifact_paths(args.seed)
    reports = Path(cfg.REPORTS_DIR)
    plots = Path(cfg.PLOTS_DIR)
    lib = Path(cfg.LIB_DIR)
    te = cfg.DIAGNOSTIC_DEFAULTS["te_evidence"]

    audit_json = paths["flat_window_bandpower_audit_json"]
    audit_csv = paths["flat_window_bandpower_audit_csv"]

    return [
        (
            "te surrogates",
            lib / "te_surrogates.py",
            [
                "--patients", str(te["patients"]),
                "--surrogates", str(te["surrogates"]),
                "--seed", str(args.seed),
            ],
            [paths["te_surrogates"]],
        ),
        (
            "te masked segments",
            lib / "te_surrogates.py",
            ["--masked-segments"],
            [paths["te_masked_segments"]],
        ),
        (
            "te kl sensitivity",
            lib / "te_surrogates.py",
            ["--kl-sensitivity", "--seed", str(args.seed)],
            [paths["te_kl_sensitivity"]],
        ),
        (
            "te epoch length",
            lib / "te_epoch_length_check.py",
            ["--seed", str(args.seed)],
            [paths["te_epoch_length"]],
        ),
        (
            "plot te distribution",
            lib / "plot_te_distribution.py",
            [],
            [
                paths["plot_te_distribution"],
                paths["plot_te_sparsity"],
                paths["te_distribution"],
            ],
        ),
        (
            "flat window bandpower audit",
            lib / "scripts" / "audit_flat_window_bandpower.py",
            ["--json-out", str(audit_json), "--csv-out", str(audit_csv)],
            [audit_json, audit_csv],
        ),
        (
            "log validation loss folds",
            lib / "scripts" / "log_validation_loss_folds.py",
            [],
            [reports / f"validation_loss_folds_{tag}.json"],
        ),
        (
            "plot validation loss folds",
            lib / "scripts" / "plot_validation_loss_folds.py",
            [],
            [plots / f"validation_loss_folds_{tag}.png"],
        ),
        (
            "plot calibration",
            lib / "scripts" / "plot_calibration.py",
            [],
            [
                paths["calibration_gat_eeg_ecg"],
                paths["plot_calibration_gat_eeg_ecg"],
            ],
        ),
        (
            "plot learning curves folds",
            lib / "scripts" / "plot_learning_curves_folds.py",
            [],
            [plots / f"learning_curves_folds_{tag}.png"],
        ),
        (
            "plot occlusion top edges",
            lib / "scripts" / "plot_occlusion_top_edges.py",
            [],
            [plots / f"occlusion_top_edges_{tag}.png"],
        ),
        (
            "plot occlusion vs attention",
            lib / "scripts" / "plot_occlusion_vs_attention.py",
            [],
            [
                reports / f"occlusion_vs_attention_correlations_{tag}.json",
                plots / f"occlusion_vs_attention_{tag}.png",
            ],
        ),
        (
            "plot attention patients",
            lib / "scripts" / "plot_attention_patients.py",
            [],
            [plots / f"attention_{pid}_{tag}.png" for pid in ATTENTION_PATIENTS],
        ),
    ]


def _outputs_ready(outputs):
    missing = False
    for raw in outputs:
        path = Path(raw)
        if not path.exists():
            missing = True
            continue
        if path.is_dir():
            raise RuntimeError(
                f"11_diagnostics: corrupt artifact is a directory: {path}"
            )
        if path.is_file() and path.stat().st_size <= 0:
            raise RuntimeError(
                f"11_diagnostics: corrupt empty artifact: {path}"
            )
        if not skip_if_valid(path, label="11_diagnostics"):
            missing = True
    if missing:
        return False
    return skip_if_valid(outputs, label="11_diagnostics")


def main(argv=None) -> int:
    cfg = setup_source_runtime()
    parser = make_parser(
        "Run Approach-B v2 diagnostics, TE evidence, audits and figures "
        "sequentially under source/ (fail-fast)."
    )
    args = parser.parse_args(argv)

    if cfg is None:
        print(
            "11_diagnostics: config_approach_b_v2 not available",
            file=sys.stderr,
        )
        return 1

    child_args = ["--seed", str(args.seed), "--device", args.device]
    if args.force:
        child_args.insert(0, "--force")
    steps = _steps(cfg, args)

    if args.dry_run:
        planned = [
            f"{_display_script(SOURCE_DIR / name)} {' '.join(child_args)}"
            for name in DIAGNOSTIC_CHILDREN
        ]
        planned.extend(
            f"{_display_script(script)} {' '.join(step_args)}".rstrip()
            for _, script, step_args, _ in steps
        )
        print_dry_plan("11_diagnostics Approach-B v2", planned)
        return 0

    for name in DIAGNOSTIC_CHILDREN:
        try:
            code = run_python_file(SOURCE_DIR / name, child_args)
        except FileNotFoundError as exc:
            print(f"11_diagnostics: {exc}", file=sys.stderr)
            return 1
        if code != 0:
            print(
                f"11_diagnostics: {name} exited {code}; stopping",
                file=sys.stderr,
            )
            return code

    for label, script, step_args, outputs in steps:
        try:
            if not args.force and _outputs_ready(outputs):
                print(
                    f"11_diagnostics: reusing valid {label} artifacts "
                    f"(use --force to rerun)"
                )
                continue
            code = run_python_file(script, step_args)
        except (FileNotFoundError, RuntimeError) as exc:
            print(f"11_diagnostics: {exc}", file=sys.stderr)
            return 1
        if code != 0:
            print(
                f"11_diagnostics: {label} exited {code}; stopping",
                file=sys.stderr,
            )
            return code
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
