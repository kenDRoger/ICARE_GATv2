#!/usr/bin/env python3
from __future__ import annotations

import json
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
)

MODEL_TAG = "rf_tuned"
MODALITY = "eeg_ecg"


def _artifact_paths(cfg, seed):
    tag = f"s{int(seed)}"
    predictions = cfg.PREDICTIONS_DIR
    reports = cfg.REPORTS_DIR
    holdout = cfg.artifact_paths(seed)["holdout_rf_tuned_eeg_ecg_npz"]
    return {
        "val": predictions / f"val_{MODEL_TAG}_{MODALITY}_{tag}.npz",
        "holdout": holdout,
        "report": reports / f"eval_{MODEL_TAG}_{MODALITY}_{tag}.json",
    }


def _validate_report(path, cfg, seed):
    if not path.is_file():
        raise RuntimeError(
            f"evaluate_tuned_rf: corrupt eval report is not a file: {path}"
        )
    try:
        with path.open(encoding="utf-8") as fh:
            report = json.load(fh)
    except (json.JSONDecodeError, UnicodeDecodeError, OSError) as exc:
        raise RuntimeError(
            f"evaluate_tuned_rf: corrupt eval report {path}: {exc}"
        ) from exc
    if not isinstance(report, dict):
        raise RuntimeError(
            f"evaluate_tuned_rf: corrupt eval report {path}: "
            "expected JSON object"
        )
    expected = {
        "model": MODEL_TAG,
        "modality": MODALITY,
        "seed": int(seed),
        "val_thresh": cfg.EVAL_DEFAULTS["val_thresh"],
    }
    for key, value in expected.items():
        if report.get(key) != value:
            raise RuntimeError(
                f"evaluate_tuned_rf: mismatched eval report {path}: "
                f"{key}={report.get(key)!r}, expected {value!r}"
            )
    tag = f"s{int(seed)}"
    expected_inputs = {
        "val": f"val_{MODEL_TAG}_{MODALITY}_{tag}.npz",
        "test": f"holdout_{MODEL_TAG}_{MODALITY}_{tag}.npz",
    }
    if report.get("input_files") != expected_inputs:
        raise RuntimeError(
            f"evaluate_tuned_rf: mismatched eval report {path}: "
            f"input_files={report.get('input_files')!r}, "
            f"expected {expected_inputs!r}"
        )
    clinical = report.get("clinical")
    if not isinstance(clinical, dict) or not all(
        key in clinical for key in ("op_3", "op_5", "op_0")
    ):
        raise RuntimeError(
            f"evaluate_tuned_rf: corrupt eval report {path}: "
            "missing clinical operating points"
        )
    metrics = report.get("patient_metrics_test")
    if not isinstance(metrics, dict) or not metrics:
        raise RuntimeError(
            f"evaluate_tuned_rf: corrupt eval report {path}: "
            "missing patient_metrics_test"
        )
    checks = report.get("criterion_checks")
    if not isinstance(checks, dict) or not checks:
        raise RuntimeError(
            f"evaluate_tuned_rf: corrupt eval report {path}: "
            "missing criterion_checks"
        )


def _command(args):
    return [
        "--model", MODEL_TAG,
        "--modality", MODALITY,
        "--seed", str(args.seed),
    ]


def main(argv=None) -> int:
    cfg = setup_source_runtime()
    parser = make_parser(
        "Evaluate the tuned multimodal Random Forest arm on B2 holdout "
        "predictions (no-argument defaults; reuses valid existing report)."
    )
    args = parser.parse_args(argv)
    if cfg is None:
        print(
            "evaluate_tuned_rf: config_approach_b_v2 not available",
            file=sys.stderr,
        )
        return 1

    script = cfg.LIB_DIR / "evaluate.py"
    paths = _artifact_paths(cfg, args.seed)
    cmd_args = _command(args)

    if args.dry_run:
        return run_python_file(script, cmd_args, dry_run=True)

    if paths["report"].exists():
        try:
            _validate_report(paths["report"], cfg, args.seed)
        except (RuntimeError, OSError) as exc:
            print(str(exc), file=sys.stderr)
            return 1
        if not args.force:
            print(
                "evaluate_tuned_rf: reusing valid Approach-B v2 eval report "
                f"({paths['report']}); use --force to rerun"
            )
            return 0

    missing = [
        path
        for path in (paths["val"], paths["holdout"])
        if not path.is_file() or path.stat().st_size <= 0
    ]
    if missing:
        print(
            "evaluate_tuned_rf: required Approach-B v2 prediction input(s) "
            "unavailable; cannot run evaluation without inventing metrics: "
            + ", ".join(str(path) for path in missing),
            file=sys.stderr,
        )
        return 1

    return run_python_file(script, cmd_args, dry_run=False)


if __name__ == "__main__":
    raise SystemExit(main())
