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
    run_python_file,
    setup_source_runtime,
    skip_if_valid,
)


def build_steps(cfg, seed):
    lib = cfg.LIB_DIR
    scripts = lib / "scripts"
    return [
        ("stats", lib / "stats.py",
         ["--primary", "gat", "--modality", "eeg_ecg", "--seed", str(seed)],
         ["stats_gat_eeg_ecg"], seed),
        ("analyse_tuning_default", lib / "analyse_tuning_default.py",
         ["--seed", str(seed)], ["tuning_default"], seed),
        ("holdout_diff_ci", lib / "holdout_diff_ci.py",
         ["--seed", str(seed)], ["holdout_diff_ci"], seed),
        ("tuned_rf_paired_row", scripts / "tuned_rf_paired_row.py",
         [], ["holdout_diff_ci_tuned_rf"], cfg.SEED),
        ("holdout_auc_ci", lib / "holdout_auc_ci.py",
         [], ["holdout_auc_ci"], cfg.SEED),
        ("confusion_counts", lib / "confusion_counts.py",
         [], ["confusion_counts"], cfg.SEED),
        ("build_patient_threshold_table",
         scripts / "build_patient_threshold_table.py",
         [], ["patient_threshold_status"], cfg.SEED),
        ("mcnemar_holdout", lib / "mcnemar_holdout.py",
         ["--seed", str(seed)], ["mcnemar"], seed),
        ("clopper_pearson", lib / "clopper_pearson.py",
         [], ["clopper_pearson"], cfg.SEED),
        ("prob_overlap", lib / "prob_overlap.py",
         [], ["prob_overlap"], cfg.SEED),
        ("fidelity_effect_size", lib / "fidelity_effect_size.py",
         [], ["fidelity_effect_size"], cfg.SEED),
        ("error_case_profile", lib / "error_case_profile.py",
         ["--seed", str(seed)], ["error_case_profile"], seed),
        ("challenge_score_check", lib / "challenge_score_check.py",
         [], ["challenge_score_check"], cfg.SEED),
        ("modality_probability_spread",
         scripts / "modality_probability_spread.py",
         [], ["modality_probability_spread"], cfg.SEED),
        ("training_diagnostics_no_overfit", lib / "training_diagnostics.py",
         ["--skip-overfit"], ["training_diagnostics"], cfg.SEED),
        ("training_diagnostics", lib / "training_diagnostics.py",
         [], ["training_diagnostics"], cfg.SEED),
        ("run_repeated_cv_modality", lib / "run_repeated_cv_modality.py",
         ["--modality", "eeg", "ecg", "--jobs", str(
             cfg.DEFAULTS["diagnostics"]["repeated_cv"][
                 "modality_repeated_cv_jobs"])],
         ["repeated_cv_eeg", "repeated_cv_ecg"], cfg.SEED),
    ]


def _validate_artifacts(cfg, steps):
    valid = {}
    for _, _, _, keys, artifact_seed in steps:
        artifacts = cfg.artifact_paths(artifact_seed)
        for key in keys:
            cache_key = (artifact_seed, key)
            if cache_key in valid:
                continue
            path = artifacts[key]
            if path.is_dir():
                raise RuntimeError(
                    f"09_statistics: corrupt output artifact is a directory: {path}"
                )
            valid[cache_key] = (
                path.exists() and skip_if_valid([path], label="09_statistics")
            )
    return valid


def main(argv=None) -> int:
    cfg = setup_source_runtime()
    parser = make_parser(
        "Run the downstream Approach-B v2 statistical tests and report "
        "scripts in README order."
    )
    args = parser.parse_args(argv)

    if cfg is None:
        print("09_statistics: config_approach_b_v2 not available", file=sys.stderr)
        return 1

    steps = build_steps(cfg, args.seed)

    if args.dry_run:
        for _, script, cmd_args, _, _ in steps:
            run_python_file(script, cmd_args, dry_run=True)
        return 0

    try:
        valid = _validate_artifacts(cfg, steps)
    except (RuntimeError, OSError) as exc:
        print(str(exc), file=sys.stderr)
        return 1

    for label, script, cmd_args, keys, artifact_seed in steps:
        if not args.force and all(valid[(artifact_seed, key)] for key in keys):
            print(
                f"09_statistics: reusing valid {label} artifact(s) "
                "(use --force to rerun)"
            )
            continue
        code = run_python_file(script, cmd_args)
        if code != 0:
            print(
                f"09_statistics: {label} exited {code}; stopping",
                file=sys.stderr,
            )
            return code
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
