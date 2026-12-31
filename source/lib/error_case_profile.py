"""Per-patient profile of the holdout errors of the multimodal GAT.

Every one of the 54 holdout patients is described on the variables the error
analysis can actually observe: transfer-entropy state, usable (non-degenerate)
windows, HRV availability, signal length and per-channel missingness. The 18
patients misclassified at the 0.50 threshold are then compared with the 36
classified correctly.

Nothing is trained and no cache is written; the stored holdout predictions,
the cached transfer-entropy matrices and the processed windows are only read.

Run from the repository root:
    .venv/bin/python source/lib/error_case_profile.py --seed 42
"""
import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from graph.transfer_entropy import (  # noqa: E402
    CONNECTIVITY_DIR, TransferEntropyStore,
    load_npz_channels, load_npz_mask, load_windows,
)
from features.parquet_loader import HRV_FEATURE_COLUMNS, load_validity  # noqa: E402
from paths import (  # noqa: E402
    PREDICTIONS_DIR, REPORTS_DIR, SIGNAL_DIR, display_path,
)

REPORT = REPORTS_DIR
PRED = PREDICTIONS_DIR / 'holdout_gat_eeg_ecg_s{seed}.npz'
CONFUSION = REPORT / 'confusion_counts_s42.json'
OUT = REPORT / 'error_case_profile_s{seed}.json'

THRESHOLD = 0.50
WINDOWS = ('early', 'late')


def load_holdout(seed):
    with np.load(PRED.parent / PRED.name.format(seed=seed)) as d:
        return ([str(p) for p in d['patient_id']],
                np.asarray(d['outcome'], dtype=int),
                np.asarray(d['prob'], dtype=float))


def hrv_state(patient_id, validity):
    rows = validity[validity['Patient_ID'] == patient_id]
    cells = rows[HRV_FEATURE_COLUMNS].to_numpy(dtype=bool)
    observed = int(cells.sum())
    return {
        'source': 'recording' if observed else 'development_pool_fallback',
        'observed_cell_fraction': round(float(cells.mean()), 4) if cells.size else None,
        'clip_rows': int(len(rows)),
        'observed_cells': observed,
    }


def window_state(patient_id, usable):
    samples, degenerate = {}, []
    for window in WINDOWS:
        suffix = '' if window == 'early' else '_late'
        path = SIGNAL_DIR / f'ICARE_{patient_id}{suffix}.npz'
        if path.exists():
            samples[window] = int(load_npz_mask(patient_id, SIGNAL_DIR,
                                                suffix=suffix).shape[1])
            if window not in usable:
                degenerate.append(window)
    return {
        'usable': usable,
        'degenerate': degenerate,
        'early_degenerate': 'early' in degenerate,
        'late_degenerate': 'late' in degenerate,
        'samples': samples,
        'samples_total': int(sum(samples.values())),
    }


def missingness(patient_id):
    total = []
    for suffix in ('', '_late'):
        if not (SIGNAL_DIR / f'ICARE_{patient_id}{suffix}.npz').exists():
            continue
        mask = load_npz_mask(patient_id, SIGNAL_DIR, suffix=suffix)
        total.append(mask.mean(axis=1))
    channels = list(load_npz_channels(patient_id, SIGNAL_DIR)[1])
    per_channel = np.mean(total, axis=0)
    return {
        'overall_fraction': round(float(per_channel.mean()), 4),
        'per_channel': {str(ch): round(float(f), 4)
                        for ch, f in zip(channels, per_channel)},
    }


def _median(values):
    return round(float(np.median(values)), 4) if len(values) else None


def _block(members):
    n = len(members)
    return {
        'n': n,
        'te_entirely_zero': sum(r['te']['entirely_zero'] for r in members),
        'te_entirely_zero_share': round(
            sum(r['te']['entirely_zero'] for r in members) / n, 4),
        'te_nonzero_offdiagonal_edges_median': _median(
            [r['te']['nonzero_offdiagonal_edges'] for r in members]),
        'has_degenerate_window': sum(bool(r['windows']['degenerate'])
                                     for r in members),
        'has_degenerate_window_share': round(
            sum(bool(r['windows']['degenerate']) for r in members) / n, 4),
        'early_degenerate': sum(r['windows']['early_degenerate']
                                for r in members),
        'late_degenerate': sum(r['windows']['late_degenerate']
                               for r in members),
        'hrv_development_pool_fallback': sum(
            r['hrv']['source'] == 'development_pool_fallback' for r in members),
        'hrv_observed_cell_fraction_median': _median(
            [r['hrv']['observed_cell_fraction'] for r in members
             if r['hrv']['observed_cell_fraction'] is not None]),
        'signal_samples_median': _median(
            [r['windows']['samples_total'] for r in members]),
        'missingness_overall_median': _median(
            [r['missingness']['overall_fraction'] for r in members]),
    }


def compare(rows):
    errors = [r for r in rows if not r['correct']]
    correct = [r for r in rows if r['correct']]
    errors_block, correct_block = _block(errors), _block(correct)
    per_channel = {}
    for group, members in (('errors', errors), ('correct', correct)):
        names = list(members[0]['missingness']['per_channel'])
        per_channel[group] = {
            ch: _median([m['missingness']['per_channel'][ch] for m in members])
            for ch in names
        }
    return {
        'errors': errors_block,
        'correct': correct_block,
        'identical_proportions': {
            'te_entirely_zero': errors_block['te_entirely_zero_share']
            == correct_block['te_entirely_zero_share'],
            'has_degenerate_window': errors_block['has_degenerate_window_share']
            == correct_block['has_degenerate_window_share'],
        },
        'missingness_per_channel_median': per_channel,
    }


def self_check(rows, comparison):
    assert len(rows) == 54, len(rows)
    errors = [r for r in rows if not r['correct']]
    assert len(errors) == 18, len(errors)
    assert len(rows) - len(errors) == 36
    fp = sum(1 for r in errors if r['outcome_code'] == 0)
    fn = sum(1 for r in errors if r['outcome_code'] == 1)
    assert (fp, fn) == (9, 9), (fp, fn)
    stored = json.loads(CONFUSION.read_text())['models']['Multimodal GAT']['counts']
    assert stored == {'tp': 25, 'fp': 9, 'tn': 11, 'fn': 9}, stored
    for r in rows:
        if not r['windows']['usable']:
            assert r['te']['entirely_zero'], r['patient_id']
        assert set(r['windows']['usable']) | set(r['windows']['degenerate']) \
            <= set(r['windows']['samples']), r['patient_id']
        assert 0.0 <= r['missingness']['overall_fraction'] <= 1.0, r['patient_id']
        assert r['hrv']['source'] in ('recording', 'development_pool_fallback')
        assert r['windows']['samples_total'] > 0, r['patient_id']
    assert comparison['errors']['n'] == 18 and comparison['correct']['n'] == 36


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--seed', type=int, default=42)
    args = ap.parse_args()

    patient_ids, outcomes, probs = load_holdout(args.seed)
    assert len(patient_ids) == len(set(patient_ids))
    store = TransferEntropyStore()
    validity = load_validity()
    cohort = {m.group(1) for m in
              (re.match(r'te_(\d+)_', p.name)
               for p in CONNECTIVITY_DIR.glob('te_[0-9][0-9][0-9][0-9]_*.npz'))}

    rows = []
    for pid, outcome, prob in zip(patient_ids, outcomes, probs):
        assert pid in cohort, pid
        te = store[pid]
        offdiag = te[~np.eye(te.shape[0], dtype=bool)]
        usable = load_windows(pid)
        predicted = int(prob >= THRESHOLD)
        rows.append({
            'patient_id': pid,
            'outcome': 'Poor' if outcome else 'Good',
            'outcome_code': int(outcome),
            'probability': round(float(prob), 4),
            'predicted': 'Poor' if predicted else 'Good',
            'correct': bool(predicted == int(outcome)),
            'te': {
                'nonzero_offdiagonal_edges': int(np.count_nonzero(offdiag)),
                'offdiagonal_edges': int(offdiag.size),
                'entirely_zero': bool(np.all(te == 0)),
                'max_te': round(float(te.max()), 6),
            },
            'windows': window_state(pid, usable),
            'hrv': hrv_state(pid, validity),
            'missingness': missingness(pid),
        })

    comparison = compare(rows)
    self_check(rows, comparison)

    payload = {
        'tool': 'error_case_profile',
        'seed': args.seed,
        'threshold': THRESHOLD,
        'positive_class': 'poor outcome (CPC 3-5)',
        'source': '{}/holdout_gat_eeg_ecg_s{}.npz '
                  '(keys: patient_id, outcome, prob), the cached '
                  'transfer-entropy matrices and the processed windows'.format(
                      display_path(PREDICTIONS_DIR), args.seed),
        'variables': {
            'transfer_entropy': 'non-zero off-diagonal edges of the cached '
                                '20x20 matrix, and whether the matrix is entirely zero',
            'windows': "windows the cached matrix was built from (its 'windows' "
                       'field); a window missing from it had no varying cleaned EEG',
            'hrv_source': "the pre-imputation HRV observability frame: 'recording' "
                          'when at least one HRV cell was measured, '
                          "'development_pool_fallback' when every cell was imputed "
                          'from the development-pool median',
            'signal_length': 'samples in the processed early and late windows',
            'missingness': 'per-channel observed-sample fraction of those windows',
            'recruitment_site': 'unavailable: the raw release carries no hospital '
                                'or site column',
        },
        'counts': {
            'patients': len(rows),
            'errors': sum(not r['correct'] for r in rows),
            'correct': sum(r['correct'] for r in rows),
            'poor_outcome': int(outcomes.sum()),
            'good_outcome': int((outcomes == 0).sum()),
            'false_positives': sum(1 for r in rows
                                  if not r['correct'] and r['outcome_code'] == 0),
            'false_negatives': sum(1 for r in rows
                                   if not r['correct'] and r['outcome_code'] == 1),
        },
        'comparison': comparison,
        'per_patient': rows,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    out = OUT.parent / OUT.name.format(seed=args.seed)
    out.write_text(json.dumps(payload, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({'counts': payload['counts'],
                      'comparison': {k: v for k, v in comparison.items()
                                     if k != 'missingness_per_channel_median'}},
                     indent=2))
    print('written:', display_path(out))
    return 0


if __name__ == '__main__':
    sys.exit(main())
