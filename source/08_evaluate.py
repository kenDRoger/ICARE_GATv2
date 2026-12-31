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
)

EVALUATE_FILES = [
    "evaluate_default_gat.py",
    "evaluate_tuned_gat.py",
    "evaluate_eeg_only_gat.py",
    "evaluate_ecg_only_gat.py",
    "evaluate_untuned_rf.py",
    "evaluate_tuned_rf.py",
    "evaluate_untuned_resnet.py",
    "evaluate_tuned_resnet.py",
]


def main(argv=None) -> int:
    cfg = setup_source_runtime()
    parser = make_parser(
        "Run holdout evaluation of the eight Approach-B v2 reported model "
        "arms sequentially under source/ (fail-fast)."
    )
    args = parser.parse_args(argv)

    if cfg is None:
        print(
            "08_evaluate: config_approach_b_v2 not available",
            file=sys.stderr,
        )
        return 1

    child_args = ["--seed", str(args.seed), "--device", args.device]
    if args.force:
        child_args.insert(0, "--force")

    if args.dry_run:
        print_dry_plan(
            "08_evaluate Approach-B v2",
            [f"source/{name} {' '.join(child_args)}" for name in EVALUATE_FILES],
        )
        return 0

    for name in EVALUATE_FILES:
        try:
            code = run_python_file(SOURCE_DIR / name, child_args)
        except FileNotFoundError as exc:
            print(f"08_evaluate: {exc}", file=sys.stderr)
            return 1
        if code != 0:
            print(
                f"08_evaluate: {name} exited {code}; stopping",
                file=sys.stderr,
            )
            return code
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
