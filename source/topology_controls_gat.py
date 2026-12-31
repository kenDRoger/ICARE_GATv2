#!/usr/bin/env python3
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

SOURCE_DIR = Path(__file__).resolve().parent
SOURCE_LIB = SOURCE_DIR / "lib"
if str(SOURCE_LIB) not in sys.path:
    sys.path.insert(0, str(SOURCE_LIB))

from source_runner import (  # noqa: E402
    make_parser,
    print_dry_plan,
    setup_source_runtime,
)

TOPOLOGIES = ("per_patient_te", "random_graph", "fully_connected")


def _expected_artifacts(cfg, seed):
    reports = Path(cfg.REPORTS_DIR)
    main_artifact = Path(cfg.artifact_paths(seed)["per_patient_graph"])
    histories = [
        reports / f"topology_{name}_fold{k}_history_s{seed}.json"
        for name in TOPOLOGIES
        for k in range(1, int(cfg.N_FOLDS) + 1)
    ]
    return main_artifact, histories


def _load_json(path, label):
    path = Path(path)
    if not path.is_file():
        raise RuntimeError(f"topology_controls_gat: corrupt {label} is not a file: {path}")
    try:
        with path.open(encoding="utf-8") as fh:
            return json.load(fh)
    except (json.JSONDecodeError, UnicodeDecodeError, OSError) as exc:
        raise RuntimeError(
            f"topology_controls_gat: corrupt {label} {path}: {exc}"
        ) from exc


def _validate_report(path, cfg, seed):
    report = _load_json(path, "B2 report")
    if not isinstance(report, dict):
        raise RuntimeError(
            f"topology_controls_gat: corrupt B2 report {path}: expected JSON object"
        )
    expected_fields = {
        "model": "gat_topology_controls",
        "modality": cfg.PRIMARY_MODALITY,
        "seed": int(seed),
        "n_folds": int(cfg.N_FOLDS),
    }
    for key, value in expected_fields.items():
        if report.get(key) != value:
            raise RuntimeError(
                f"topology_controls_gat: mismatched B2 report {path}: "
                f"{key}={report.get(key)!r}, expected {value!r}"
            )
    if not isinstance(report.get("best_params"), dict) or not report["best_params"]:
        raise RuntimeError(
            f"topology_controls_gat: mismatched B2 report {path}: missing best_params"
        )
    topologies = report.get("topologies")
    if not isinstance(topologies, dict) or set(topologies) != set(TOPOLOGIES):
        raise RuntimeError(
            f"topology_controls_gat: mismatched B2 report {path}: expected "
            f"topologies {sorted(TOPOLOGIES)}"
        )
    expected_folds = {str(k) for k in range(1, int(cfg.N_FOLDS) + 1)}
    for name in TOPOLOGIES:
        entry = topologies[name]
        if not isinstance(entry, dict):
            raise RuntimeError(
                f"topology_controls_gat: corrupt B2 report {path}: "
                f"topology {name} is not an object"
            )
        fold_aucs = entry.get("fold_aucs")
        if not isinstance(fold_aucs, dict) or set(fold_aucs) != expected_folds:
            raise RuntimeError(
                f"topology_controls_gat: mismatched B2 report {path}: "
                f"topology {name} fold_aucs must cover folds 1-{cfg.N_FOLDS}"
            )
        for k, auc in fold_aucs.items():
            if isinstance(auc, bool) or not isinstance(auc, (int, float)) or not math.isfinite(float(auc)):
                raise RuntimeError(
                    f"topology_controls_gat: corrupt B2 report {path}: "
                    f"topology {name} fold {k} AUC is not finite"
                )
        for key in ("mean_auc", "std_auc"):
            value = entry.get(key)
            if value is not None and (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(float(value))
            ):
                raise RuntimeError(
                    f"topology_controls_gat: corrupt B2 report {path}: "
                    f"topology {name} {key} is not finite"
                )


def _validate_history(path):
    history = _load_json(path, "fold history")
    if not isinstance(history, dict) or not isinstance(history.get("history"), list):
        raise RuntimeError(
            f"topology_controls_gat: corrupt fold history {path}: "
            "expected JSON object with a history list"
        )


def _validate_all(cfg, seed, main_artifact, histories):
    _validate_report(main_artifact, cfg, seed)
    for path in histories:
        _validate_history(path)


def main(argv=None) -> int:
    cfg = setup_source_runtime()
    parser = make_parser(
        "Run the Approach-B v2 GAT topology-control diagnostic "
        "(no-argument defaults; reuses valid existing artifacts)."
    )
    args = parser.parse_args(argv)
    if cfg is None:
        print(
            "topology_controls_gat: config_approach_b_v2 not available",
            file=sys.stderr,
        )
        return 1

    main_artifact, histories = _expected_artifacts(cfg, args.seed)
    expected = [main_artifact, *histories]
    diagnostic_args = [
        "--model", "gat",
        "--modality", cfg.PRIMARY_MODALITY,
        "--seed", str(args.seed),
        "--late-window",
        "--jobs", str(cfg.JOBS),
        "--topology-controls",
    ]
    if args.device != cfg.DEVICE:
        diagnostic_args.extend(["--device", args.device])

    if args.dry_run:
        print_dry_plan(
            "topology_controls_gat Approach-B v2",
            [
                "action: build plan/features/TE store then "
                "run_experiments.run_topology_controls",
                "rx args: " + " ".join(diagnostic_args),
                f"report: {main_artifact}",
                f"fold histories: {len(histories)} files under {Path(cfg.REPORTS_DIR)}",
                f"seed={args.seed} device={args.device} jobs={cfg.JOBS} "
                f"force={args.force}",
            ],
        )
        return 0

    present = [p for p in expected if Path(p).exists()]
    if present and len(present) != len(expected):
        missing = [p for p in expected if not Path(p).exists()]
        print(
            "topology_controls_gat: incomplete existing B2 state; missing: "
            + ", ".join(str(p) for p in missing),
            file=sys.stderr,
        )
        return 1

    if len(present) == len(expected):
        try:
            _validate_all(cfg, args.seed, main_artifact, histories)
        except (RuntimeError, OSError) as exc:
            print(str(exc), file=sys.stderr)
            return 1
        if not args.force:
            print(
                "topology_controls_gat: reusing valid Approach-B v2 artifacts "
                f"({main_artifact}); use --force to rerun"
            )
            return 0

    try:
        import features.parquet_loader as pl
        import run_experiments as rx
        from graph.fold_graphs import plan_patients

        rx_args = rx._parse_args(diagnostic_args)
        rx_args.device = rx._resolve_device(
            None if rx_args.device == "auto" else rx_args.device
        )
        md = rx.load_patient_outcomes()
        plan = rx.build_plan(md, n_splits=rx_args.n_folds)
        sub = pl.load_features(
            strict=True, reference_patients=plan.cv_pool_patients
        )
        sub = sub[sub["Patient_ID"].isin(plan_patients(plan))]
        store = rx.precompute_plan_te(plan, jobs=rx_args.jobs)
        payload = rx.run_topology_controls(rx_args, plan, sub, store)
    except (
        ImportError,
        FileNotFoundError,
        RuntimeError,
        ValueError,
        OSError,
        json.JSONDecodeError,
    ) as exc:
        print(f"topology_controls_gat: {exc}", file=sys.stderr)
        return 1
    print(
        "TOPOLOGY_CONTROLS_DONE",
        payload if isinstance(payload, dict) else type(payload),
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
