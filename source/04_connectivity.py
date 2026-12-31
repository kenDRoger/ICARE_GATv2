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
    print_dry_plan,
    run_python_file,
    setup_source_runtime,
    skip_if_valid,
)


def _validate_te_cache(path, te_params, label):
    if path.is_dir():
        raise RuntimeError(
            f"04_connectivity: corrupt {label} is a directory: {path}"
        )
    if not path.is_file() or path.stat().st_size <= 0:
        raise RuntimeError(f"04_connectivity: corrupt {label}: {path}")
    try:
        import numpy as np

        with np.load(path, allow_pickle=False) as archive:
            if "te" not in archive.files:
                raise RuntimeError(
                    f"04_connectivity: corrupt {label} {path}: missing 'te'"
                )
            matrix = archive["te"]
            if "params" in archive.files:
                recorded = json.loads(str(archive["params"][0]))
                if recorded != te_params:
                    raise RuntimeError(
                        f"04_connectivity: mismatched TE params in {label} "
                        f"{path}: {recorded!r} != {te_params!r}"
                    )
        if matrix.shape != (20, 20) or not np.isfinite(matrix).all():
            raise RuntimeError(
                f"04_connectivity: corrupt {label} {path}: "
                f"shape {matrix.shape} or non-finite values"
            )
    except RuntimeError:
        raise
    except Exception as exc:
        raise RuntimeError(
            f"04_connectivity: corrupt {label} {path}: {exc}"
        ) from exc
    return True


def _validate_cohort(cfg, path):
    if path.is_dir():
        raise RuntimeError(
            f"04_connectivity: corrupt connectivity artifact is a directory: {path}"
        )
    if not skip_if_valid([path], label="04_connectivity"):
        raise RuntimeError(
            f"04_connectivity: corrupt or unreadable cohort descriptor: {path}"
        )
    try:
        with path.open(encoding="utf-8") as fh:
            spec = json.load(fh)
    except (json.JSONDecodeError, UnicodeDecodeError, OSError) as exc:
        raise RuntimeError(
            f"04_connectivity: corrupt cohort descriptor {path}: {exc}"
        ) from exc
    if not isinstance(spec, dict):
        raise RuntimeError(
            f"04_connectivity: corrupt cohort descriptor {path}: expected object"
        )

    cache_file = spec.get("cache_file")
    if not isinstance(cache_file, str) or not cache_file:
        raise RuntimeError(
            f"04_connectivity: corrupt cohort descriptor {path}: missing cache_file"
        )
    if spec.get("te_params") != cfg.TE_PARAMS:
        raise RuntimeError(
            f"04_connectivity: mismatched TE params in {path}: "
            f"{spec.get('te_params')!r} != {cfg.TE_PARAMS!r}"
        )

    try:
        from graph.transfer_entropy import te_cache_tag
    except ImportError as exc:
        raise RuntimeError(
            f"04_connectivity: cannot validate TE cache tag: {exc}"
        ) from exc
    expected_tag = te_cache_tag(cfg.TE_PARAMS)
    if spec.get("params_tag") != expected_tag:
        raise RuntimeError(
            f"04_connectivity: mismatched params_tag in {path}: "
            f"{spec.get('params_tag')!r} != {expected_tag!r}"
        )

    cache_path = path.parent / cache_file
    if not cache_path.is_file() or cache_path.stat().st_size <= 0:
        raise RuntimeError(
            f"04_connectivity: missing or empty cohort TE cache: {cache_path}"
        )
    _validate_te_cache(cache_path, dict(cfg.TE_PARAMS), "cohort TE cache")
    return True


def _validate_precompute_outputs(cfg):
    from cv import build_plan, load_patient_outcomes
    from graph import fold_graphs as fg
    from graph.transfer_entropy import te_cache_tag

    plan = build_plan(load_patient_outcomes())
    params = dict(cfg.TE_PARAMS)
    params_tag = te_cache_tag(params)
    connectivity_dir = Path(cfg.CONNECTIVITY_DIR)

    for patient_id in fg.plan_patients(plan):
        path = connectivity_dir / f"te_{patient_id}_{params_tag}.npz"
        if not path.exists():
            return False
        _validate_te_cache(path, params, "per-patient TE cache")

    for fold in plan.folds:
        path = Path(
            fg._aggregated_path("fold", fold.number, fold.train.tolist(), params)
        )
        if not path.exists():
            return False
        _validate_te_cache(path, params, f"fold {fold.number} TE aggregate")

    path = Path(
        fg._aggregated_path(
            "holdout", "-", plan.cv_pool_patients.tolist(), params
        )
    )
    if not path.exists():
        return False
    _validate_te_cache(path, params, "holdout TE aggregate")

    cohort_path = cfg.artifact_paths(plan.seed)["connectivity_cohort"]
    if cohort_path.exists():
        _validate_cohort(cfg, cohort_path)
    return True


def main(argv=None) -> int:
    cfg = setup_source_runtime()
    parser = make_parser(
        "Approach-B v2 connectivity stage (copied source/lib/graph/fold_graphs.py)."
    )
    args = parser.parse_args(argv)
    if cfg is None:
        print("04_connectivity: config_approach_b_v2 not available", file=sys.stderr)
        return 1

    script = cfg.LIB_DIR / "graph" / "fold_graphs.py"
    cmd_args = ["--precompute", "--jobs", str(cfg.JOBS)]
    cohort_path = cfg.artifact_paths(args.seed)["connectivity_cohort"]

    if args.dry_run:
        print_dry_plan(
            "04_connectivity Approach-B v2",
            [
                f"connectivity_dir: {cfg.CONNECTIVITY_DIR}",
                f"cohort_artifact: {cohort_path}",
                f"jobs: {cfg.JOBS}",
                f"seed: {args.seed}",
                f"device: {args.device}",
                f"force: {args.force}",
            ],
        )
        return run_python_file(script, cmd_args, dry_run=True)

    if not args.force and _validate_precompute_outputs(cfg):
        print(
            f"04_connectivity: reusing valid Approach-B v2 connectivity artifacts in "
            f"{cfg.CONNECTIVITY_DIR} (use --force to rerun)"
        )
        return 0

    return run_python_file(script, cmd_args, dry_run=False)


if __name__ == "__main__":
    raise SystemExit(main())
