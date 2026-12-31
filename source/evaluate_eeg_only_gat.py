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

MODEL = "gat"
MODALITY = "eeg"


def _validate_report(path, cfg, seed):
    try:
        with path.open(encoding="utf-8") as fh:
            report = json.load(fh)
    except (json.JSONDecodeError, UnicodeDecodeError, OSError) as exc:
        raise RuntimeError(
            f"evaluate_eeg_only_gat: corrupt eval report {path}: {exc}"
        ) from exc
    if not isinstance(report, dict):
        raise RuntimeError(
            f"evaluate_eeg_only_gat: corrupt eval report {path}: "
            "expected JSON object"
        )
    expected = {
        "model": MODEL,
        "modality": MODALITY,
        "seed": int(seed),
        "val_thresh": cfg.EVAL_DEFAULTS["val_thresh"],
    }
    for key, value in expected.items():
        if report.get(key) != value:
            raise RuntimeError(
                f"evaluate_eeg_only_gat: mismatched eval report {path}: "
                f"{key}={report.get(key)!r}, expected {value!r}"
            )
    tag = f"s{int(seed)}"
    expected_input_files = {
        "val": f"val_{MODEL}_{MODALITY}_{tag}.npz",
        "test": f"holdout_{MODEL}_{MODALITY}_{tag}.npz",
    }
    if report.get("input_files") != expected_input_files:
        raise RuntimeError(
            f"evaluate_eeg_only_gat: mismatched eval report {path}: "
            f"input_files={report.get('input_files')!r}, "
            f"expected {expected_input_files!r}"
        )
    for key in ("patient_metrics_test", "clinical", "criterion_checks"):
        if not isinstance(report.get(key), dict) or not report[key]:
            raise RuntimeError(
                f"evaluate_eeg_only_gat: corrupt eval report {path}: "
                f"missing {key}"
            )


def _command(args):
    return [
        "--model", MODEL,
        "--modality", MODALITY,
        "--seed", str(args.seed),
    ]


def main(argv=None) -> int:
    cfg = setup_source_runtime()
    parser = make_parser(
        "Evaluate the EEG-only GAT arm on the holdout "
        "(Approach-B v2 defaults; README B2 evaluate command)."
    )
    args = parser.parse_args(argv)
    if cfg is None:
        print(
            "evaluate_eeg_only_gat: config_approach_b_v2 not available",
            file=sys.stderr,
        )
        return 1

    script = cfg.LIB_DIR / "evaluate.py"
    cmd_args = _command(args)
    report_path = cfg.artifact_paths(args.seed)["eval_gat_eeg"]

    if args.dry_run:
        return run_python_file(script, cmd_args, dry_run=True)

    if report_path.exists():
        try:
            _validate_report(report_path, cfg, args.seed)
        except RuntimeError as exc:
            print(str(exc), file=sys.stderr)
            return 1
        if not args.force:
            print(
                "evaluate_eeg_only_gat: reusing valid Approach-B v2 eval report "
                f"({report_path}); use --force to rerun"
            )
            return 0

    return run_python_file(script, cmd_args, dry_run=False)


if __name__ == "__main__":
    raise SystemExit(main())
