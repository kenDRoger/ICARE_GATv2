#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from features.parquet_loader import (  # noqa: E402
    BANDS, STANDARD_EEG_CHANNELS, add_relative_power,
)
from paths import PREDICTIONS_DIR, REPORTS_DIR, display_path  # noqa: E402

PROCESSED = ROOT / 'data' / 'processed'
B2_DIR = ROOT / 'data' / 'processed_approach_b_v2'
B2_QC = B2_DIR / 'qc'
PARQUET = PROCESSED / 'processed_data_v2.parquet'
TE_MASKED = REPORTS_DIR / 'te_masked_segments_s42.json'
TE_DIST = REPORTS_DIR / 'te_distribution_s42.json'
COHORT_CSV = PREDICTIONS_DIR / 'patients_gat_eeg_ecg_s42.csv'
RAW_DIR = ROOT / 'data' / 'raw'
OUT_JSON = REPORTS_DIR / 'flat_window_bandpower_audit_s42.json'
OUT_CSV = REPORTS_DIR / 'flat_window_bandpower_audit_s42.csv'

FLAT_STD = 1e-12
QC_FLAG_STD = 1e-6
FLATLINE_STD = 1e-4
MISSING_ABS = 1e-6
ELIGIBILITY_MAX_MISSING = 0.30
OBS_THRESHOLD = 0.5
CLIP_SECONDS = 10

ABS_COLS = [f'{ch}_{band}' for ch in STANDARD_EEG_CHANNELS for band in BANDS]
REL_COLS = [f'{ch}_{band}_Rel' for ch in STANDARD_EEG_CHANNELS for band in BANDS]


def _flat_std(signals: np.ndarray) -> tuple[bool, float, float]:
    std = np.asarray(signals[:19], dtype=np.float64).std(axis=1)
    return bool(np.all(std < FLAT_STD)), float(std.min()), float(std.max())


def _mask_summary(mask: np.ndarray, fs: int) -> dict:
    m = np.asarray(mask)
    eeg = m[:19]
    observed = float(eeg.mean())
    spw = int(fs * CLIP_SECONDS)
    n_clips = eeg.shape[1] // spw
    ratios = eeg[:, :n_clips * spw].reshape(19, n_clips, spw).mean(axis=2)
    bits = ratios >= OBS_THRESHOLD
    return {
        'observed_fraction_eeg': round(observed, 6),
        'missing_ratio_eeg': round(1.0 - observed, 6),
        'eligible_30pct_from_saved_mask': bool(10 * (1.0 - observed) <= 3.0 + 1e-12),
        'n_10s_clips': int(n_clips),
        'bit0_channel_slots': int((~bits).sum()),
        'bit1_channel_slots': int(bits.sum()),
        'clips_with_any_bit0': int((~bits).any(axis=0).sum()),
        'clips_all_bits1': int(bits.all(axis=0).sum()),
    }


def _bandpower_stats(df: pd.DataFrame) -> dict:
    if df is None or len(df) == 0:
        return {'parquet_clips': 0}
    abs_arr = df[ABS_COLS].to_numpy(dtype=np.float64).reshape(len(df), 19, 4)
    rel_arr = df[REL_COLS].to_numpy(dtype=np.float64).reshape(len(df), 19, 4)
    return {
        'parquet_clips': int(len(df)),
        'all_zero_abs_clips': int((abs_arr == 0.0).all(axis=(1, 2)).sum()),
        'all_zero_rel_clips': int((rel_arr == 0.0).all(axis=(1, 2)).sum()),
        'zero_abs_channel_clips': int((abs_arr == 0.0).all(axis=2).sum()),
        'zero_rel_channel_clips': int((rel_arr == 0.0).all(axis=2).sum()),
        'any_nonzero_abs_clips': int((abs_arr != 0.0).any(axis=(1, 2)).sum()),
        'abs_max': round(float(np.nanmax(abs_arr)), 6),
        'all_finite': bool(np.isfinite(abs_arr).all() and np.isfinite(rel_arr).all()),
    }


def _read_qc(stem: str) -> dict | None:
    p = B2_QC / f'{stem}.json'
    if not p.exists():
        return None
    return json.loads(p.read_text())


def _qc_summary(q: dict | None) -> dict:
    if q is None:
        return {'b2_qc_exists': False}
    native = q.get('native_EEG_counts') or {}
    frac = native.get('fraction')
    std = np.asarray(q.get('std') or [], dtype=float)
    return {
        'b2_qc_exists': True,
        'b2_qc_native_missing_fraction': round(float(frac), 6) if frac is not None else None,
        'b2_qc_eligible_30pct_native': bool(frac is not None and frac <= ELIGIBILITY_MAX_MISSING + 1e-12),
        'b2_qc_std_min': round(float(std.min()), 6) if std.size else None,
        'b2_qc_std_max': round(float(std.max()), 6) if std.size else None,
        'b2_qc_negligible_channels': int(len(q.get('negligible_channels') or [])),
        'b2_qc_signal_status': q.get('signal_qc_status'),
        'b2_qc_selection_status': q.get('selection_status'),
        'b2_qc_eeg_source': (q.get('source') or {}).get('eeg'),
        'b2_qc_start': (q.get('source') or {}).get('start'),
        'b2_qc_end': (q.get('source') or {}).get('end'),
        'b2_qc_fs': (q.get('source') or {}).get('fs'),
    }


def _raw_compare(qc: dict, raw_index: dict[tuple[str, str], Path] | None = None) -> dict:
    if qc is None:
        return {'raw_exists_for_source': False}
    src = qc.get('source') or {}
    name = src.get('eeg')
    split = 'training_late' if 'training_late' in str(src.get('eeg_path', '')).lower() else 'training'
    pid = str(qc.get('patient_id', '')).zfill(4)
    candidate = RAW_DIR / split / pid / f'{name}.hea'
    if not candidate.exists():
        return {'raw_exists_for_source': False}
    base = candidate.with_suffix('')
    out = {'raw_exists_for_source': True, 'raw_record': str(candidate.relative_to(ROOT))}
    try:
        import wfdb
        start, end, fs = int(src.get('start')), int(src.get('end')), int(src.get('fs'))
        hdr = wfdb.rdheader(str(base))
        ch_idx = [hdr.sig_name.index(ch) for ch in STANDARD_EEG_CHANNELS]
        rec = wfdb.rdrecord(str(base), sampfrom=start, sampto=end,
                            channels=ch_idx)
        sig = np.asarray(rec.p_signal, dtype=np.float64).T
        std = np.nanstd(sig, axis=1)
        out.update({
            'raw_sample_count': int(sig.shape[1]),
            'raw_std_min': round(float(np.nanmin(std)), 6),
            'raw_std_max': round(float(np.nanmax(std)), 6),
            'raw_all_channels_below_1e-12': bool(np.all(std < FLAT_STD)),
            'raw_nonfinite_samples': int((~np.isfinite(sig)).sum()),
            'raw_compared_ok': f'{rec.fs}' == f'{fs}',
        })
    except Exception as exc:  # noqa: BLE001
        out['raw_error'] = f'{type(exc).__name__}: {exc}'
    return out


def _dist_stats(vals: list[float]) -> dict:
    a = np.asarray([v for v in vals if v is not None and math.isfinite(v)], dtype=float)
    if not a.size:
        return {'n': 0}
    return {
        'n': int(a.size), 'min': round(float(a.min()), 6),
        'median': round(float(np.median(a)), 6), 'max': round(float(a.max()), 6),
    }


def run(progress_every: int = 0) -> tuple[dict, list[dict]]:
    cohort_rows = list(csv.DictReader(COHORT_CSV.open(newline='')))
    cohort = sorted({r['patient_id'].zfill(4) for r in cohort_rows})
    te_masked = json.loads(TE_MASKED.read_text())
    te_dist = json.loads(TE_DIST.read_text())
    masked_by = {r['patient']: r for r in te_masked['per_patient']}
    assert len(cohort) == 269, len(cohort)
    assert set(cohort) == set(masked_by), 'cohort mismatch with te_masked report'

    parquet = pd.read_parquet(PARQUET)
    parquet = add_relative_power(parquet)
    ids = parquet['Patient_ID'].astype(str)
    parquet['_window'] = np.where(ids.str.endswith('_late'), 'late', 'early')
    parquet['_pid'] = ids.str.removesuffix('_late').str.zfill(4)
    pq_groups = {(pid, w): g for (pid, w), g in parquet.groupby(['_pid', '_window'], sort=False)}

    raw_index = {p.stem: p.with_suffix('') for p in RAW_DIR.rglob('*_EEG.hea')}

    rows: list[dict] = []
    t0 = time.time()
    for i_pid, pid in enumerate(cohort, 1):
        if progress_every and (i_pid % progress_every == 0 or i_pid == 1 or i_pid == len(cohort)):
            print(f'[audit] patient {i_pid}/{len(cohort)} pid={pid} elapsed={time.time()-t0:.1f}s', file=sys.stderr, flush=True)
        for window in ('early', 'late'):
            suffix = '' if window == 'early' else '_late'
            old_path = PROCESSED / f'ICARE_{pid}{suffix}.npz'
            b2_path = B2_DIR / f'ICARE_{pid}{suffix}.npz'
            stem = f'ICARE_{pid}{suffix}.npz'

            rec = {'patient': pid, 'window': window, 'in_cohort': True}
            if old_path.exists():
                with np.load(old_path) as z:
                    fs = int(z['sampling_rate'][0])
                    eeg_std = np.asarray(z['eeg_clean'], dtype=np.float64)[:19].std(axis=1)
                    flat, smin, smax = _flat_std(z['eeg_clean'])
                    n_below_qc = int((eeg_std < QC_FLAG_STD).sum())
                    ms = _mask_summary(z['missing_mask'], fs)
                rec.update({
                    'old_npz_exists': True, 'old_flat': flat,
                    'old_std_min': round(smin, 12), 'old_std_max': round(smax, 12),
                    'old_channels_below_1e-6': n_below_qc,
                    **{f'old_{k}': v for k, v in ms.items()},
                })
            else:
                rec.update({'old_npz_exists': False, 'old_flat': None})

            if b2_path.exists():
                with np.load(b2_path) as z:
                    fs2 = int(z['sampling_rate'][0])
                    bflat, bmin, bmax = _flat_std(z['eeg_clean'])
                    m2 = np.asarray(z['missing_mask'])
                    bobs = float(m2[:19].mean())
                rec.update({
                    'b2_npz_exists': True, 'b2_flat': bflat,
                    'b2_std_min': round(bmin, 6), 'b2_std_max': round(bmax, 6),
                    'b2_saved_mask_observed_fraction_eeg': round(bobs, 6),
                    'b2_saved_mask_missing_ratio_eeg': round(1.0 - bobs, 6),
                })
            else:
                rec.update({'b2_npz_exists': False, 'b2_flat': None})

            q = _read_qc(stem)
            rec.update(_qc_summary(q))
            rec.update(_raw_compare(q))

            rec.update(_bandpower_stats(pq_groups.get((pid, window))))
            rows.append(rec)

    flat_pids = sorted({r['patient'] for r in rows if r.get('old_flat')})
    by_pid_windows = {}
    for r in rows:
        by_pid_windows.setdefault(r['patient'], {})[r['window']] = r.get('old_flat')
    early_only = sum(1 for p in by_pid_windows if by_pid_windows[p].get('early') and not by_pid_windows[p].get('late'))
    late_only = sum(1 for p in by_pid_windows if by_pid_windows[p].get('late') and not by_pid_windows[p].get('early'))
    both_flat = sum(1 for p in by_pid_windows if by_pid_windows[p].get('early') and by_pid_windows[p].get('late'))
    neither_flat = sum(1 for p in by_pid_windows if not by_pid_windows[p].get('early') and not by_pid_windows[p].get('late'))
    b2_by_pid_windows = {}
    for r in rows:
        if r.get('b2_npz_exists'):
            b2_by_pid_windows.setdefault(r['patient'], {})[r['window']] = r.get('b2_flat')
    b2_early_only = sum(1 for p in b2_by_pid_windows if b2_by_pid_windows[p].get('early') and not b2_by_pid_windows[p].get('late'))
    b2_late_only = sum(1 for p in b2_by_pid_windows if b2_by_pid_windows[p].get('late') and not b2_by_pid_windows[p].get('early'))
    b2_both_flat = sum(1 for p in b2_by_pid_windows if b2_by_pid_windows[p].get('early') and b2_by_pid_windows[p].get('late'))
    b2_neither_flat = sum(1 for p in b2_by_pid_windows if not b2_by_pid_windows[p].get('early') and not b2_by_pid_windows[p].get('late'))
    b2_degenerate_patients = sum(
        1 for p in cohort
        if sum(1 for w in ('early', 'late')
               if b2_by_pid_windows.get(p, {}).get(w) is False) < 2
    )
    flat_windows = [r for r in rows if r.get('old_flat')]
    nonflat_windows = [r for r in rows if r.get('old_npz_exists') and not r.get('old_flat')]

    b2_flat_windows = [r for r in rows if r.get('b2_flat')]
    oldflat_b2flat = [r for r in flat_windows if r.get('b2_flat')]
    oldflat_b2nonflat = [r for r in flat_windows if r.get('b2_npz_exists') and not r.get('b2_flat')]
    oldflat_b2missing = [r for r in flat_windows if not r.get('b2_npz_exists')]

    def summary_from(records: list[dict]) -> dict:
        return {
            'windows': len(records),
            'old_flat_windows': sum(1 for r in records if r.get('old_flat')),
            'b2_flat_windows': sum(1 for r in records if r.get('b2_flat')),
            'old_missing_ratio': _dist_stats([r.get('old_missing_ratio_eeg') for r in records]),
            'old_observed_fraction': _dist_stats([r.get('old_observed_fraction_eeg') for r in records]),
            'b2_saved_missing_ratio': _dist_stats([r.get('b2_saved_mask_missing_ratio_eeg') for r in records]),
            'b2_qc_native_missing_fraction': _dist_stats([r.get('b2_qc_native_missing_fraction') for r in records]),
            'old_eligible_30pct_windows': sum(1 for r in records if r.get('old_eligible_30pct_from_saved_mask')),
            'old_ineligible_30pct_windows': sum(1 for r in records if r.get('old_npz_exists') and not r.get('old_eligible_30pct_from_saved_mask')),
            'b2_qc_exists': sum(1 for r in records if r.get('b2_qc_exists')),
            'b2_qc_native_eligible_30pct': sum(1 for r in records if r.get('b2_qc_eligible_30pct_native')),
            'parquet_windows_with_rows': sum(1 for r in records if r.get('parquet_clips', 0) > 0),
            'parquet_windows_all_zero_abs': sum(1 for r in records if r.get('parquet_clips', 0) > 0 and r.get('all_zero_abs_clips') == r.get('parquet_clips')),
            'parquet_windows_all_zero_rel': sum(1 for r in records if r.get('parquet_clips', 0) > 0 and r.get('all_zero_rel_clips') == r.get('parquet_clips')),
            'parquet_zero_abs_channel_clips': sum(int(r.get('zero_abs_channel_clips', 0)) for r in records),
            'parquet_zero_rel_channel_clips': sum(int(r.get('zero_rel_channel_clips', 0)) for r in records),
            'parquet_clips_total': sum(int(r.get('parquet_clips', 0)) for r in records),
            'old_bit0_channel_slots': sum(int(r.get('old_bit0_channel_slots', 0)) for r in records),
            'old_clips_with_any_bit0': sum(int(r.get('old_clips_with_any_bit0', 0)) for r in records),
        }

    raw_flat = [r for r in flat_windows if r.get('raw_exists_for_source')]
    old_matches = {
        'patients': te_masked['counts']['patients'] == len(cohort),
        'zero': te_masked['counts']['zero'] == both_flat,
        'zero_patients_all_windows_flat': te_masked['counts']['zero_with_every_window_flat'] == both_flat,
        'nonzero_with_a_flat_window': te_masked['counts']['nonzero_with_a_flat_window'] == (early_only + late_only),
        'at_least_one_degenerate_window': te_dist['at_least_one_degenerate_window'] == len(flat_pids),
        'windows_both_usable': te_dist['windows_both'] == neither_flat,
        'windows_late_only_usable': te_dist['windows_late_only'] == early_only,
        'windows_early_only_usable': te_dist['windows_early_only'] == late_only,
        'windows_none_usable': te_dist['windows_none'] == both_flat,
        'all_zero_matrices': te_dist['all_zero_matrices'] == both_flat,
    }
    b2_matches = {
        'patients': te_masked['counts']['patients'] == len(cohort),
        'zero': te_masked['counts']['zero'] == b2_both_flat,
        'zero_patients_all_windows_flat': te_masked['counts']['zero_with_every_window_flat'] == b2_both_flat,
        'nonzero_with_a_flat_window': te_masked['counts']['nonzero_with_a_flat_window'] == (b2_early_only + b2_late_only),
        'at_least_one_degenerate_window': te_dist['at_least_one_degenerate_window'] == b2_degenerate_patients,
        'windows_both_usable': te_dist['windows_both'] == b2_neither_flat,
        'windows_late_only_usable': te_dist['windows_late_only'] == b2_early_only,
        'windows_early_only_usable': te_dist['windows_early_only'] == b2_late_only,
        'windows_none_usable': te_dist['windows_none'] == b2_both_flat,
        'all_zero_matrices': te_dist['all_zero_matrices'] == b2_both_flat,
    }
    active_source = os.environ.get('ICARE_SIGNAL_SOURCE', 'legacy')
    active_matches = b2_matches if active_source == 'approach_b_v2' else old_matches
    meta = {
        'audit': 'flat_window_bandpower_missingness_s42',
        'purpose': 'Reconciled flat-window, missingness, observation-bit and band-power audit for revision #22',
        'sources': {
            'cohort': display_path(COHORT_CSV),
            'old_model_npz_dir': display_path(PROCESSED),
            'feature_parquet': display_path(PARQUET),
            'b2_npz_dir': display_path(B2_DIR),
            'b2_qc_dir': display_path(B2_QC),
            'te_masked_report': display_path(TE_MASKED),
            'te_distribution_report': display_path(TE_DIST),
        },
        'thresholds': {
            'flat_std_all_19_channels_lt': FLAT_STD,
            'qc_flag_std_lt': QC_FLAG_STD,
            'flatline_mask_std_lt': FLATLINE_STD,
            'missing_abs_lt': MISSING_ABS,
            'eligibility_max_missing_ratio': ELIGIBILITY_MAX_MISSING,
            'observation_bit_threshold': OBS_THRESHOLD,
            'clip_seconds': CLIP_SECONDS,
        },
        'cohort': {
            'patients': len(cohort),
            'windows_rows': len(rows),
            'old_flat_patients': len(flat_pids),
            'old_flat_windows': len(flat_windows),
            'early_only_flat_patients': early_only,
            'late_only_flat_patients': late_only,
            'both_flat_patients': both_flat,
            'neither_flat_patients': neither_flat,
            'matches_te_masked_counts': active_matches,
            'matches_old_model_flat_counts': old_matches,
            'matches_b2_flat_counts': b2_matches,
            'b2_flat_windows': b2_flat_windows,
            'b2_patients_with_flat_window': len({r['patient'] for r in b2_flat_windows}),
        },
        'flat_windows': summary_from(flat_windows),
        'nonflat_windows': summary_from(nonflat_windows),
        'b2_comparison': {
            'b2_flat_windows_cohort': len(b2_flat_windows),
            'b2_flat_patients_cohort': len({r['patient'] for r in b2_flat_windows}),
            'old_flat_windows_total': len(flat_windows),
            'old_flat_windows_still_flat_b2': len(oldflat_b2flat),
            'old_flat_windows_nonflat_b2': len(oldflat_b2nonflat),
            'old_flat_windows_missing_b2': len(oldflat_b2missing),
            'old_flat_windows_b2_qc_present': sum(1 for r in flat_windows if r.get('b2_qc_exists')),
            'old_flat_windows_b2_qc_native_eligible': sum(1 for r in flat_windows if r.get('b2_qc_eligible_30pct_native')),
            'old_flat_windows_b2_qc_native_ineligible': sum(1 for r in flat_windows if r.get('b2_qc_exists') and not r.get('b2_qc_eligible_30pct_native')),
            'old_flat_windows_b2_saved_mask_eligible': sum(1 for r in flat_windows if r.get('b2_saved_mask_missing_ratio_eeg', 1.0) <= ELIGIBILITY_MAX_MISSING),
            'old_flat_parquet_all_zero_abs_windows': sum(1 for r in flat_windows if r.get('parquet_clips', 0) > 0 and r.get('all_zero_abs_clips') == r.get('parquet_clips')),
            'old_flat_parquet_all_zero_rel_windows': sum(1 for r in flat_windows if r.get('parquet_clips', 0) > 0 and r.get('all_zero_rel_clips') == r.get('parquet_clips')),
        },
        'raw_provenance': {
            'raw_patient_ids_on_disk': sorted({p.parent.name for p in RAW_DIR.rglob('*_EEG.hea')}),
            'raw_flat_windows_compared': len(raw_flat),
            'raw_flat_windows_compared_ok': sum(1 for r in raw_flat if r.get('raw_compared_ok')),
            'raw_flat_windows_raw_flat': sum(1 for r in raw_flat if r.get('raw_all_channels_below_1e-12')),
            'raw_flat_windows_errors': sum(1 for r in raw_flat if r.get('raw_error')),
            'raw_flat_window_details': [
                {k: r.get(k) for k in (
                    'patient', 'window', 'raw_record', 'raw_sample_count', 'raw_std_min',
                    'raw_std_max', 'raw_all_channels_below_1e-12', 'old_flat',
                    'b2_flat', 'b2_std_min', 'b2_std_max', 'b2_qc_start', 'b2_qc_end',
                    'raw_compared_ok', 'raw_error')}
                for r in raw_flat
            ],
            'raw_missing_flat_patients_count': len(flat_pids) - len({r['patient'] for r in raw_flat}),
        },
    }
    if not all(meta['cohort']['matches_te_masked_counts'].values()):
        raise SystemExit(
            'audit consistency mismatch against active te_masked/te_distribution reports')
    return meta, rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--json-out', type=Path, default=OUT_JSON)
    ap.add_argument('--csv-out', type=Path, default=OUT_CSV)
    ap.add_argument('--progress-every', type=int, default=50)
    args = ap.parse_args()
    meta, rows = run(progress_every=args.progress_every)
    args.json_out.parent.mkdir(parents=True, exist_ok=True)
    args.json_out.write_text(json.dumps(meta, indent=2, sort_keys=True) + '\n')
    fields = sorted({k for r in rows for k in r})
    with args.csv_out.open('w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, '') for k in fields})
    print(json.dumps({
        'json': str(args.json_out), 'csv': str(args.csv_out),
        'cohort': meta['cohort'],
        'flat_windows': meta['flat_windows'],
        'b2_comparison': meta['b2_comparison'],
        'raw_provenance': {k: v for k, v in meta['raw_provenance'].items() if k != 'raw_flat_window_details'},
    }, indent=2))


if __name__ == '__main__':
    main()
