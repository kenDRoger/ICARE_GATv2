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


def _select_stages(cfg, args, parser):
    names = list(cfg.STAGE_NAMES)

    if args.only is not None:
        if args.from_stage is not None or args.to_stage is not None:
            parser.error("--only cannot be combined with --from/--to")
        wanted = [s.strip() for s in args.only.split(",") if s.strip()]
        if not wanted:
            parser.error("--only needs at least one stage name")
        unknown = [s for s in wanted if s not in names]
        if unknown:
            parser.error(
                "unknown stage(s): " + ", ".join(unknown)
                + "; valid: " + ", ".join(names)
            )
        return list(dict.fromkeys(wanted))

    start = args.from_stage or names[0]
    end = args.to_stage or names[-1]
    for flag, value in (("--from", start), ("--to", end)):
        if value not in names:
            parser.error(
                f"invalid {flag} stage {value!r}; valid: " + ", ".join(names)
            )
    first, last = names.index(start), names.index(end)
    if first > last:
        parser.error(f"--from {start} runs after --to {end}")
    return names[first:last + 1]


def main(argv=None) -> int:
    cfg = setup_source_runtime()
    parser = make_parser(
        "Run Approach-B v2 stages 01_data through 11_diagnostics "
        "sequentially (fail-fast)."
    )
    parser.add_argument(
        "--from", dest="from_stage", metavar="STAGE",
        help="first stage to run (default: 01_data)",
    )
    parser.add_argument(
        "--to", dest="to_stage", metavar="STAGE",
        help="last stage to run (default: 11_diagnostics)",
    )
    parser.add_argument(
        "--only", metavar="STAGE[,STAGE...]",
        help="run only these stages, comma-separated "
             "(cannot be combined with --from/--to)",
    )
    args = parser.parse_args(argv)

    if cfg is None:
        print(
            "run_all_stages: config_approach_b_v2 not available",
            file=sys.stderr,
        )
        return 1

    stages = _select_stages(cfg, args, parser)

    child_args = ["--seed", str(args.seed), "--device", args.device]
    if args.force:
        child_args.insert(0, "--force")

    if args.dry_run:
        print_dry_plan(
            "run_all_stages Approach-B v2",
            [f"source/{stage}.py {' '.join(child_args)}" for stage in stages],
        )
        return 0

    for stage in stages:
        try:
            code = run_python_file(SOURCE_DIR / f"{stage}.py", child_args)
        except FileNotFoundError as exc:
            print(f"run_all_stages: {exc}", file=sys.stderr)
            return 1
        if code != 0:
            print(
                f"run_all_stages: {stage} exited {code}; stopping",
                file=sys.stderr,
            )
            return code
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
