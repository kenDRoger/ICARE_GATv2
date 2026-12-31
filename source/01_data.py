#!/usr/bin/env python3
from __future__ import annotations

import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "lib"))
from source_runner import (  # noqa: E402
    make_parser,
    print_dry_plan,
    require_paths,
    setup_source_runtime,
)


def _norm_pid(value):
    pid = str(value or "").strip()
    return pid.zfill(4) if pid.isdigit() and len(pid) < 4 else pid


def _sample(values, limit=3):
    values = sorted(values)
    shown = ", ".join(values[:limit])
    return shown + (f", ... (+{len(values) - limit})" if len(values) > limit else "")


def _inspect_raw(root, label, errors):
    info = {
        "patients": set(),
        "records": set(),
        "paired_bases": set(),
        "records_count": 0,
        "files": 0,
    }
    if not root.is_dir():
        errors.append(f"{label}: not a directory: {root}")
        return info
    patient_dirs = sorted(
        p for p in root.iterdir() if p.is_dir() and not p.name.startswith(".")
    )
    if not patient_dirs:
        errors.append(f"{label}: no patient directories in {root}")
        return info
    for patient_dir in patient_dirs:
        pid = patient_dir.name
        info["patients"].add(pid)
        hea_files = sorted(patient_dir.glob("*.hea"))
        mat_files = sorted(patient_dir.glob("*.mat"))
        if not hea_files and not mat_files:
            errors.append(f"{label}: patient directory has no records: {patient_dir}")
            continue
        info["files"] += len(hea_files) + len(mat_files)
        eeg_bases = set()
        ecg_bases = set()
        for hea in hea_files:
            info["records_count"] += 1
            stem = hea.name[:-4]
            info["records"].add((pid, stem))
            if hea.stat().st_size <= 0:
                errors.append(f"{label}: empty header {patient_dir.name}/{hea.name}")
            mat = hea.with_suffix(".mat")
            if not mat.is_file() or mat.stat().st_size <= 0:
                errors.append(
                    f"{label}: missing/empty data file for "
                    f"{patient_dir.name}/{hea.name}"
                )
            if hea.name.endswith("_EEG.hea"):
                eeg_bases.add(hea.name[:-8])
            elif hea.name.endswith("_ECG.hea"):
                ecg_bases.add(hea.name[:-8])
        for mat in mat_files:
            if not mat.with_suffix(".hea").is_file():
                errors.append(f"{label}: .mat without .hea {patient_dir.name}/{mat.name}")
        for base in sorted(eeg_bases):
            if base not in ecg_bases:
                errors.append(
                    f"{label}: EEG record without ECG pair {patient_dir.name}/{base}_EEG"
                )
        for base in sorted(ecg_bases):
            if base not in eeg_bases:
                errors.append(
                    f"{label}: ECG record without EEG pair {patient_dir.name}/{base}_ECG"
                )
        for base in eeg_bases & ecg_bases:
            info["paired_bases"].add((pid, base))
    if info["records_count"] == 0:
        errors.append(f"{label}: no .hea records found in {root}")
    return info


def _inspect_csv(path, label, required_columns, errors):
    info = {"rows": 0, "patients": set(), "rows_data": []}
    try:
        with path.open(newline="", encoding="utf-8") as fh:
            reader = csv.DictReader(fh)
            header = reader.fieldnames or []
            missing = [c for c in required_columns if c not in header]
            if missing:
                errors.append(f"{label}: missing columns {', '.join(missing)}")
                return info
            for row in reader:
                info["rows"] += 1
                pid = _norm_pid(row.get("patient_id"))
                if not pid:
                    errors.append(f"{label}: row {info['rows']} has empty patient_id")
                info["patients"].add(pid)
                info["rows_data"].append(row)
    except (OSError, UnicodeDecodeError, csv.Error) as exc:
        errors.append(f"{label}: unreadable CSV {path}: {exc}")
        return info
    if info["rows"] == 0:
        errors.append(f"{label}: no data rows in {path}")
    return info


def _cross_check_coverage(early, metadata, late, late_csv, errors):
    raw_patients = {pid for pid, _ in early["paired_bases"]}
    meta_patients = metadata["patients"]
    missing_meta = meta_patients - raw_patients
    if missing_meta:
        errors.append(
            f"metadata: {len(missing_meta)}/{len(meta_patients)} patient IDs lack "
            f"paired raw records in RAW_DIR (e.g. {_sample(missing_meta)})"
        )
    orphan_raw_patients = early["patients"] - meta_patients
    if orphan_raw_patients:
        errors.append(
            f"early: {len(orphan_raw_patients)} raw patient IDs missing from metadata "
            f"(e.g. {_sample(orphan_raw_patients)})"
        )

    candidate_patients = {pid for pid in late_csv["patients"] if pid}
    late_patients = late["patients"]
    missing_late_patients = candidate_patients - late_patients
    if missing_late_patients:
        errors.append(
            f"late_candidates: {len(missing_late_patients)}/{len(candidate_patients)} "
            f"patient IDs lack directories in LATE_RAW_DIR "
            f"(e.g. {_sample(missing_late_patients)})"
        )
    orphan_late_patients = late_patients - candidate_patients
    if orphan_late_patients:
        errors.append(
            f"late: {len(orphan_late_patients)} raw patient IDs missing from "
            f"late_candidates (e.g. {_sample(orphan_late_patients)})"
        )

    candidate_record_ids = set()
    missing_records = []
    incomplete_records = []
    for row in late_csv["rows_data"]:
        pid = _norm_pid(row.get("patient_id"))
        eeg = str(row.get("eeg_record") or "").strip()
        ecg = str(row.get("ecg_record") or "").strip()
        candidate_record_ids.add((pid, eeg))
        candidate_record_ids.add((pid, ecg))
        eeg_present = (pid, eeg) in late["records"]
        ecg_present = (pid, ecg) in late["records"]
        if not eeg_present or not ecg_present:
            missing_records.append(f"{pid}:{eeg}")
            continue
        eeg_base = eeg[:-4] if eeg.endswith("_EEG") else eeg
        ecg_base = ecg[:-4] if ecg.endswith("_ECG") else ecg
        if eeg_base != ecg_base or (pid, eeg_base) not in late["paired_bases"]:
            incomplete_records.append(f"{pid}:{eeg}/{ecg}")
    if missing_records:
        examples = ", ".join(sorted(missing_records)[:3])
        errors.append(
            f"late_candidates: {len(missing_records)}/{late_csv['rows']} rows have "
            f"record IDs absent from LATE_RAW_DIR (e.g. {examples})"
        )
    if incomplete_records:
        examples = ", ".join(sorted(incomplete_records)[:3])
        errors.append(
            f"late_candidates: {len(incomplete_records)}/{late_csv['rows']} rows "
            f"reference incomplete EEG/ECG pairs (e.g. {examples})"
        )
    orphan_late_records = late["records"] - candidate_record_ids
    if orphan_late_records:
        examples = ", ".join(sorted(f"{p}:{r}" for p, r in orphan_late_records)[:3])
        errors.append(
            f"late: {len(orphan_late_records)} raw record IDs missing from "
            f"late_candidates (e.g. {examples})"
        )


def main(argv=None):
    config = setup_source_runtime()
    if config is None:
        print("[ERROR] source/config_approach_b_v2.py is not importable", file=sys.stderr)
        return 1
    parser = make_parser(
        "Validate local Approach-B v2 raw data presence/integrity (read-only, no S3)."
    )
    args = parser.parse_args(argv)

    required = [
        config.RAW_DIR,
        config.LATE_RAW_DIR,
        config.METADATA_FILE,
        config.LATE_CANDIDATES_CSV,
    ]
    if args.dry_run:
        print_dry_plan(
            "01_data — local raw-data validation (read-only, no S3)",
            [
                ("raw_dir:", config.RAW_DIR),
                ("late_raw_dir:", config.LATE_RAW_DIR),
                ("metadata:", config.METADATA_FILE),
                ("late_candidates:", config.LATE_CANDIDATES_CSV),
                f"seed={args.seed} device={args.device} force={args.force}",
                "validate .hea/.mat presence, pairing, CSV schemas and ID coverage; write nothing",
            ],
        )
        return 0

    try:
        require_paths(required, label="raw data inputs")
    except FileNotFoundError as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1

    errors = []
    early = _inspect_raw(config.RAW_DIR, "early", errors)
    late = _inspect_raw(config.LATE_RAW_DIR, "late", errors)
    metadata = _inspect_csv(
        config.METADATA_FILE,
        "metadata",
        ("patient_id", "cpc_score", "outcome_label"),
        errors,
    )
    late_csv = _inspect_csv(
        config.LATE_CANDIDATES_CSV,
        "late_candidates",
        ("patient_id", "eeg_record", "ecg_record", "hour_offset"),
        errors,
    )
    _cross_check_coverage(early, metadata, late, late_csv, errors)
    print(
        f"[01_data] early: {len(early['patients'])} patients, "
        f"{early['records_count']} records, {early['files']} files, "
        f"{len(early['paired_bases'])} paired records | late: "
        f"{len(late['patients'])} patients, {late['records_count']} records, "
        f"{late['files']} files, {len(late['paired_bases'])} paired records | "
        f"metadata: {metadata['rows']} rows | late_candidates: "
        f"{late_csv['rows']} rows ({len(late_csv['patients'])} patients)"
    )
    if errors:
        for error in errors:
            print(f"[ERROR] {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
