#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path

SOURCE_DIR = Path(__file__).resolve().parent
SOURCE_LIB = SOURCE_DIR / "lib"
if str(SOURCE_LIB) not in sys.path:
    sys.path.insert(0, str(SOURCE_LIB))

from source_runner import (  # noqa: E402
    make_parser,
    print_dry_plan,
    require_paths,
    run_python_file,
    setup_source_runtime,
    skip_if_valid,
)

_BASELINE_ABSENT_SIGNALS = frozenset({
    "ICARE_0641_late.npz",
    "ICARE_0706_late.npz",
})


def _resolve_project_path(cfg, value):
    text = str(value).replace("\\", "/")
    path = Path(text).expanduser()
    if not path.is_absolute():
        path = cfg.PROJECT_ROOT / path
    return path.resolve()


def _signal_dir(cfg, override=None):
    raw = cfg.SIGNAL_DIR if override is None else override
    return _resolve_project_path(cfg, raw)


def _manifest_path(cfg, override=None):
    raw = cfg.MANIFEST_FILE if override is None else override
    return _resolve_project_path(cfg, raw)


def _parquet_path(cfg, override=None):
    raw = cfg.PARQUET_FILE if override is None else override
    path = _resolve_project_path(cfg, raw)
    root = Path(cfg.PROJECT_ROOT).resolve()
    if path == root or root not in path.parents:
        raise RuntimeError(
            f"03_features: parquet output must stay inside repository root "
            f"{root}: {path}"
        )
    return path


def _manifest_output_path(cfg, raw_output):
    if not isinstance(raw_output, str) or not raw_output.strip():
        raise RuntimeError("03_features: corrupt manifest: passed attempt has no output")
    return _resolve_project_path(cfg, raw_output)


def _load_manifest(cfg, manifest_path, signal_dir):
    require_paths([manifest_path, signal_dir], label="03_features B2 inputs")
    if not signal_dir.is_dir():
        raise RuntimeError(
            f"03_features: B2 signal path is not a directory: {signal_dir}"
        )
    if not manifest_path.is_file():
        raise RuntimeError(
            f"03_features: B2 manifest is not a file: {manifest_path}"
        )

    try:
        with manifest_path.open(encoding="utf-8") as fh:
            manifest = json.load(fh)
    except (json.JSONDecodeError, UnicodeDecodeError, OSError) as exc:
        raise RuntimeError(
            f"03_features: corrupt B2 manifest {manifest_path}: {exc}"
        ) from exc
    if not isinstance(manifest, dict):
        raise RuntimeError(
            f"03_features: corrupt B2 manifest {manifest_path}: expected object"
        )
    attempts = manifest.get("attempts")
    if not isinstance(attempts, list):
        raise RuntimeError(
            f"03_features: corrupt B2 manifest {manifest_path}: missing attempts list"
        )

    seen_attempts = set()
    seen_outputs = set()
    expected_files = []
    expected_names = set()
    missing_allowed = []
    for entry in attempts:
        if not isinstance(entry, dict):
            raise RuntimeError(
                f"03_features: corrupt B2 manifest {manifest_path}: "
                "invalid attempt entry"
            )
        patient_id = entry.get("patient_id")
        window = entry.get("window")
        if not isinstance(patient_id, str) or not patient_id:
            raise RuntimeError(
                f"03_features: corrupt B2 manifest {manifest_path}: "
                "attempt missing patient_id"
            )
        if window not in ("early", "late"):
            raise RuntimeError(
                f"03_features: corrupt B2 manifest {manifest_path}: "
                f"invalid window for patient {patient_id}: {window!r}"
            )
        key = (patient_id, window)
        if key in seen_attempts:
            raise RuntimeError(
                f"03_features: corrupt B2 manifest {manifest_path}: "
                f"duplicate attempt {patient_id}/{window}"
            )
        seen_attempts.add(key)

        if (
            entry.get("integrity_status") != "passed"
            or entry.get("selection_status") != "selected"
        ):
            continue

        output = _manifest_output_path(cfg, entry.get("output"))
        if output.parent != signal_dir.resolve():
            raise RuntimeError(
                f"03_features: mismatched B2 manifest output for "
                f"{patient_id}/{window}: {output} is outside signal directory "
                f"{signal_dir}"
            )
        if output in seen_outputs:
            raise RuntimeError(
                f"03_features: corrupt B2 manifest {manifest_path}: "
                f"duplicate output {output}"
            )
        seen_outputs.add(output)

        if not output.exists():
            if output.name in _BASELINE_ABSENT_SIGNALS:
                missing_allowed.append(output.name)
                continue
            raise RuntimeError(
                f"03_features: missing B2 signal referenced by manifest: {output}"
            )
        if not output.is_file() or output.stat().st_size <= 0:
            raise RuntimeError(
                f"03_features: corrupt/empty B2 signal referenced by manifest: "
                f"{output}"
            )
        expected_files.append(output)
        expected_names.add(output.name)

    if len(missing_allowed) != len(set(missing_allowed)):
        raise RuntimeError(
            f"03_features: corrupt B2 manifest {manifest_path}: "
            "duplicate allowlisted missing signal"
        )

    actual_names = {p.name for p in signal_dir.glob("*.npz")}
    missing_from_dir = expected_names - actual_names
    unlisted = actual_names - expected_names
    if missing_from_dir:
        raise RuntimeError(
            "03_features: manifest-selected B2 signals missing from signal "
            f"directory {signal_dir}: {', '.join(sorted(missing_from_dir)[:5])}"
        )
    if unlisted:
        raise RuntimeError(
            "03_features: unlisted B2 signal(s) not selected by manifest in "
            f"{signal_dir}: {', '.join(sorted(unlisted)[:5])}"
        )
    if not expected_files:
        raise RuntimeError(
            f"03_features: B2 manifest {manifest_path} selects no usable signals"
        )
    return sorted(expected_files)


def _validate_parquet(cfg, parquet_path, expected_files):
    if parquet_path.is_dir():
        raise RuntimeError(
            f"03_features: corrupt parquet artifact is a directory: {parquet_path}"
        )
    if not parquet_path.is_file() or parquet_path.stat().st_size <= 0:
        raise RuntimeError(
            f"03_features: missing/empty parquet artifact: {parquet_path}"
        )

    try:
        import pandas as pd
        from features import parquet_loader as pl
    except Exception as exc:
        raise RuntimeError(
            f"03_features: cannot load parquet validation runtime: {exc}"
        ) from exc

    try:
        df = pd.read_parquet(parquet_path)
    except Exception as exc:
        raise RuntimeError(
            f"03_features: corrupt parquet artifact {parquet_path}: {exc}"
        ) from exc

    expected_columns = list(pl.EXPECTED_COLUMNS)
    if list(df.columns) != expected_columns:
        missing = [c for c in expected_columns if c not in df.columns]
        extra = [c for c in df.columns if c not in expected_columns]
        raise RuntimeError(
            f"03_features: mismatched parquet schema in {parquet_path}: "
            f"missing={missing[:5]}, extra={extra[:5]}"
        )

    expected_ids = {
        Path(p).stem.replace("ICARE_", "") for p in expected_files
    }
    if df["Patient_ID"].isna().any():
        raise RuntimeError(
            f"03_features: parquet {parquet_path} contains null Patient_ID"
        )
    ids = df["Patient_ID"].astype(str)
    got_ids = set(ids.unique())
    if got_ids != expected_ids:
        missing = sorted(expected_ids - got_ids)
        extra = sorted(got_ids - expected_ids)
        raise RuntimeError(
            f"03_features: mismatched parquet patient coverage in {parquet_path}: "
            f"missing={missing[:5]} (+{max(len(missing) - 5, 0)}), "
            f"extra={extra[:5]} (+{max(len(extra) - 5, 0)})"
        )

    if df[["Patient_ID", "Clip"]].duplicated().any():
        raise RuntimeError(
            f"03_features: duplicate (Patient_ID, Clip) rows in {parquet_path}"
        )

    expected_clips = int(cfg.REQUIRED_MINUTES * 60) // int(cfg.WINDOW_SECONDS)
    if expected_clips <= 0:
        raise RuntimeError("03_features: invalid clip/window configuration")
    stats = df.groupby("Patient_ID")["Clip"].agg(["count", "min", "max", "nunique"])
    bad_counts = stats[
        (stats["count"] != expected_clips)
        | (stats["min"] != 1)
        | (stats["max"] != expected_clips)
        | (stats["nunique"] != expected_clips)
    ]
    if not bad_counts.empty:
        sample = ", ".join(str(x) for x in bad_counts.index[:5])
        raise RuntimeError(
            f"03_features: mismatched clip coverage in {parquet_path}: "
            f"expected clips 1..{expected_clips} per patient; bad patients "
            f"{sample}{' ...' if len(bad_counts) > 5 else ''}"
        )

    labels = df["Outcome_Label"]
    if labels.isna().any() or not set(labels.unique()).issubset({0, 1}):
        raise RuntimeError(
            f"03_features: invalid Outcome_Label values in {parquet_path}"
        )
    if (df.groupby("Patient_ID")["Outcome_Label"].nunique() > 1).any():
        raise RuntimeError(
            f"03_features: inconsistent Outcome_Label within a patient in "
            f"{parquet_path}"
        )
    return True


def _feature_config(cfg, signal_dir):
    from feature_extraction.config import Config

    return Config(
        raw_dir=str(signal_dir),
        window_seconds=int(cfg.WINDOW_SECONDS),
        hrv_lookback_seconds=int(cfg.HRV_LOOKBACK_SECONDS),
        hrv_interpolation_fs=float(cfg.HRV_INTERPOLATION_FS),
        min_rr_seconds=float(cfg.MIN_RR_SECONDS),
        max_rr_seconds=float(cfg.MAX_RR_SECONDS),
        num_eeg_channels=int(cfg.NUM_EEG_CHANNELS),
    )


def _run_worker(cfg, args):
    signal_dir = _signal_dir(cfg, args.signal_dir)
    manifest_path = _manifest_path(cfg, args.manifest)
    parquet_path = _parquet_path(cfg, args.parquet_out)

    expected_files = _load_manifest(cfg, manifest_path, signal_dir)

    from feature_extraction import pipeline
    from features import parquet_loader as pl

    feature_config = _feature_config(cfg, signal_dir)
    df = pipeline.run_pipeline(feature_config)
    if df.empty:
        raise RuntimeError(
            f"03_features: feature extraction produced no rows from {signal_dir}"
        )
    expected_columns = list(pl.EXPECTED_COLUMNS)
    missing = [c for c in expected_columns if c not in df.columns]
    if missing:
        raise RuntimeError(
            f"03_features: feature extraction missing columns: {missing[:5]}"
        )
    df = df[expected_columns]

    parquet_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{parquet_path.name}.",
        suffix=".tmp",
        dir=str(parquet_path.parent),
    )
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        df.to_parquet(tmp_path, compression="snappy", index=False)
        _validate_parquet(cfg, tmp_path, expected_files)
        os.replace(tmp_path, parquet_path)
    except Exception:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise

    print(
        f"03_features: built {parquet_path} "
        f"({len(df)} rows, {len(expected_files)} B2 signals)"
    )
    return 0


def main(argv=None) -> int:
    cfg = setup_source_runtime()
    parser = make_parser(
        "Approach-B v2 feature extraction stage: build/validate "
        "data/processed/processed_data_v2.parquet from B2 signals."
    )
    parser.add_argument("--_worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--signal-dir", default=None, help=argparse.SUPPRESS)
    parser.add_argument("--manifest", default=None, help=argparse.SUPPRESS)
    parser.add_argument("--parquet-out", default=None, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)

    if cfg is None:
        print(
            "03_features: config_approach_b_v2 not available",
            file=sys.stderr,
        )
        return 1

    if args._worker:
        try:
            return _run_worker(cfg, args)
        except Exception as exc:
            print(f"[ERROR] {exc}", file=sys.stderr)
            return 1

    signal_dir = _signal_dir(cfg)
    manifest_path = _manifest_path(cfg)
    parquet_path = _parquet_path(cfg)

    worker_args = [
        "--_worker",
        "--signal-dir", str(signal_dir),
        "--manifest", str(manifest_path),
        "--parquet-out", str(parquet_path),
        "--seed", str(args.seed),
        "--device", str(args.device),
    ]

    if args.dry_run:
        print_dry_plan(
            "03_features Approach-B v2",
            [
                f"signal_dir: {signal_dir}",
                f"manifest: {manifest_path}",
                f"parquet_out: {parquet_path}",
                f"seed: {args.seed}",
                f"device: {args.device}",
                f"force: {args.force}",
                "validate B2 manifest/signal selection, extract per-clip EEG "
                "band-power + HRV features, validate schema/coverage and "
                "atomically replace parquet; no writes during dry-run",
            ],
        )
        return run_python_file(
            Path(__file__).resolve(), worker_args, dry_run=True
        )

    try:
        expected_files = _load_manifest(cfg, manifest_path, signal_dir)
    except (FileNotFoundError, RuntimeError) as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1

    if parquet_path.exists() and not args.force:
        try:
            if not skip_if_valid(
                [parquet_path, manifest_path],
                force=False,
                label="03_features",
            ):
                raise RuntimeError(
                    f"03_features: corrupt or empty existing parquet: {parquet_path}"
                )
            _validate_parquet(cfg, parquet_path, expected_files)
        except (RuntimeError, ValueError) as exc:
            print(f"[ERROR] {exc}", file=sys.stderr)
            return 1
        print(
            f"03_features: reusing valid Approach-B v2 feature parquet "
            f"{parquet_path} (use --force to rebuild)"
        )
        return 0

    try:
        code = run_python_file(
            Path(__file__).resolve(), worker_args, dry_run=False
        )
    except Exception as exc:
        print(f"[ERROR] 03_features: {exc}", file=sys.stderr)
        return 1
    if code != 0:
        return code

    try:
        _validate_parquet(cfg, parquet_path, expected_files)
    except (RuntimeError, ValueError) as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
