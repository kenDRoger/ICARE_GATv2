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

HPO_CHILDREN = (
    "hpo_tuned_gat.py",
    "hpo_tuned_rf.py",
    "hpo_tuned_resnet.py",
)


def main(argv=None) -> int:
    cfg = setup_source_runtime()
    parser = make_parser(
        "Run the tuned GAT, tuned RF and tuned ResNet HPO studies "
        "sequentially (fail-fast; Approach-B v2 defaults)."
    )
    args = parser.parse_args(argv)

    if cfg is None:
        print("06_hpo: config_approach_b_v2 not available", file=sys.stderr)
        return 1

    child_args = ["--seed", str(args.seed), "--device", args.device]
    if args.force:
        child_args.insert(0, "--force")

    if args.dry_run:
        print_dry_plan(
            "06_hpo Approach-B v2",
            [f"source/{name} {' '.join(child_args)}" for name in HPO_CHILDREN],
        )
        return 0

    for name in HPO_CHILDREN:
        try:
            code = run_python_file(SOURCE_DIR / name, child_args)
        except FileNotFoundError as exc:
            print(f"06_hpo: {exc}", file=sys.stderr)
            return 1
        if code != 0:
            print(f"06_hpo: {name} exited {code}; stopping", file=sys.stderr)
            return code
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
