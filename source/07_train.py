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

TRAIN_FILES = [
    "train_default_gat.py",
    "train_tuned_gat.py",
    "train_eeg_only_gat.py",
    "train_ecg_only_gat.py",
    "train_untuned_rf.py",
    "train_tuned_rf.py",
    "train_untuned_resnet.py",
    "train_tuned_resnet.py",
    "build_validation_predictions.py",
]


def main(argv=None) -> int:
    cfg = setup_source_runtime()
    parser = make_parser(
        "Train the eight Approach-B v2 reported model arms, then build "
        "validation predictions, sequentially under source/ (fail-fast)."
    )
    args = parser.parse_args(argv)

    if cfg is None:
        print(
            "07_train: config_approach_b_v2 not available",
            file=sys.stderr,
        )
        return 1

    child_args = ["--seed", str(args.seed), "--device", args.device]
    if args.force:
        child_args.insert(0, "--force")

    if args.dry_run:
        print_dry_plan(
            "07_train Approach-B v2",
            [f"source/{name} {' '.join(child_args)}" for name in TRAIN_FILES],
        )
        return 0

    for name in TRAIN_FILES:
        try:
            code = run_python_file(SOURCE_DIR / name, child_args)
        except FileNotFoundError as exc:
            print(f"07_train: {exc}", file=sys.stderr)
            return 1
        if code != 0:
            print(
                f"07_train: {name} exited {code}; stopping",
                file=sys.stderr,
            )
            return code
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
