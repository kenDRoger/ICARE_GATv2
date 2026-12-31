#!/usr/bin/env python3
from __future__ import annotations

import hashlib
import json
import sys
import zipfile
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

_BASELINE_ABSENT_SIGNALS = frozenset({
    "ICARE_0641_late.npz",
    "ICARE_0706_late.npz",
})
_DIGEST_FIELDS = ("output_sha256", "sha256", "output_digest", "digest")


def _resolve_output(cfg, raw):
    path = Path(str(raw).replace("\\", "/"))
    if not path.is_absolute():
        path = cfg.PROJECT_ROOT / path
    return path


def _sha256_file(path):
    with path.open("rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()


def _validate_npz(path):
    try:
        with zipfile.ZipFile(path) as zf:
            if not zf.namelist():
                raise ValueError("empty npz archive")
            bad = zf.testzip()
            if bad is not None:
                raise ValueError(f"CRC failure in {bad}")
    except (zipfile.BadZipFile, OSError, ValueError) as exc:
        raise RuntimeError(f"02_preprocess: corrupt signal {path}: {exc}") from exc


def _validate_output_integrity(entry, path):
    digest_key = next((key for key in _DIGEST_FIELDS if entry.get(key)), None)
    if digest_key is not None:
        expected = str(entry[digest_key]).strip().lower()
        actual = _sha256_file(path)
        if actual != expected:
            raise RuntimeError(
                f"02_preprocess: digest mismatch for {path}: "
                f"expected {expected}, got {actual}"
            )
    else:
        _validate_npz(path)


def _load_manifest(cfg):
    manifest = cfg.MANIFEST_FILE
    if not manifest.exists():
        if cfg.SIGNAL_DIR.exists() and any(cfg.SIGNAL_DIR.iterdir()):
            raise RuntimeError(
                f"02_preprocess: signal directory has state but no manifest: "
                f"{cfg.SIGNAL_DIR}"
            )
        return []

    skip_if_valid([manifest], label="02_preprocess")
    try:
        with manifest.open(encoding="utf-8") as fh:
            data = json.load(fh)
    except (json.JSONDecodeError, UnicodeDecodeError, OSError) as exc:
        raise RuntimeError(
            f"02_preprocess: corrupt manifest {manifest}: {exc}"
        ) from exc

    attempts = data.get("attempts") if isinstance(data, dict) else None
    if not isinstance(attempts, list):
        raise RuntimeError(
            f"02_preprocess: corrupt manifest {manifest}: missing attempts list"
        )

    outputs = []
    expected = 0
    allowed_missing = []
    seen = set()
    for entry in attempts:
        if not isinstance(entry, dict):
            raise RuntimeError(
                f"02_preprocess: corrupt manifest {manifest}: invalid attempt entry"
            )
        if entry.get("integrity_status") != "passed":
            continue
        expected += 1
        output = entry.get("output")
        if not output:
            raise RuntimeError(
                f"02_preprocess: corrupt manifest {manifest}: passed attempt has no output"
            )
        path = _resolve_output(cfg, output)
        if path in seen:
            raise RuntimeError(
                f"02_preprocess: duplicate output in manifest {manifest}: {path}"
            )
        seen.add(path)
        if not path.exists():
            if path.name in _BASELINE_ABSENT_SIGNALS:
                allowed_missing.append(path.name)
                continue
            raise RuntimeError(
                f"02_preprocess: missing signal referenced by manifest: {path}"
            )
        if not path.is_file() or path.stat().st_size <= 0:
            raise RuntimeError(
                f"02_preprocess: corrupt signal referenced by manifest: {path}"
            )
        _validate_output_integrity(entry, path)
        outputs.append(path)
    if len(allowed_missing) != len(set(allowed_missing)):
        raise RuntimeError(
            f"02_preprocess: duplicate allowlisted missing signal in {manifest}"
        )
    if expected != len(outputs) + len(allowed_missing):
        raise RuntimeError(
            f"02_preprocess: incomplete signal set for manifest {manifest}: "
            f"expected {expected}, validated {len(outputs)}, "
            f"allowlisted missing {len(allowed_missing)}"
        )
    return outputs


def main(argv=None) -> int:
    cfg = setup_source_runtime()
    parser = make_parser(
        "Approach-B v2 preprocessing stage (copied source/lib/run_pipeline.py)."
    )
    args = parser.parse_args(argv)
    if cfg is None:
        print("02_preprocess: config_approach_b_v2 not available", file=sys.stderr)
        return 1

    mode = "both" if cfg.LATE_WINDOW else "early"
    script = cfg.LIB_DIR / "run_pipeline.py"
    cmd_args = ["--output-dir", str(cfg.SIGNAL_DIR), "--mode", mode]

    outputs = _load_manifest(cfg)
    paths = [cfg.MANIFEST_FILE, *outputs]

    if args.dry_run:
        print_dry_plan(
            "02_preprocess Approach-B v2",
            [
                f"signal_dir: {cfg.SIGNAL_DIR}",
                f"manifest: {cfg.MANIFEST_FILE}",
                f"mode: {mode}",
                f"seed: {args.seed}",
                f"device: {args.device}",
                f"force: {args.force}",
            ],
        )
        return run_python_file(script, cmd_args, dry_run=True)

    if not args.force and skip_if_valid(paths, label="02_preprocess"):
        print(
            f"02_preprocess: reusing valid Approach-B v2 artifacts in "
            f"{cfg.SIGNAL_DIR} (use --force to rerun)"
        )
        return 0

    return run_python_file(script, cmd_args, dry_run=False)


if __name__ == "__main__":
    raise SystemExit(main())
