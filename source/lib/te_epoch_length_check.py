import argparse
import csv
import json
import re
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from paths import (  # noqa: E402
    PREDICTIONS_DIR, REPORTS_DIR, RESULTS_DIR, SIGNAL_DIR,
)
from graph.transfer_entropy import (  # noqa: E402
    CONNECTIVITY_DIR, load_npz_channels, load_npz_mask, te_cache_tag,
    te_pair_masked,
)

ROOT = Path(__file__).resolve().parents[2]
RESULTS = RESULTS_DIR
REPORT = REPORTS_DIR
DISTRIBUTION = REPORT / 'te_distribution_s42.json'
PRED = PREDICTIONS_DIR / 'patients_gat_eeg_ecg_s42.csv'
OUT = REPORT / 'te_epoch_length_s42.json'

PARAMS = {'q': 3, 'k': 1, 'l': 1, 'stride': 4, 'min_run': 16}
TAG = te_cache_tag({'q': PARAMS['q'], 'stride': PARAMS['stride']})
EPOCH_SECONDS = 10
NEAR_ZERO = 1e-8
FS = 256
CAP = 60
SEED = 42


def cached_sample(distribution):
    cohort = {r['patient_id'].strip().zfill(4)
              for r in csv.DictReader(PRED.open())}
    all_zero, degenerate = [], []
    for path in sorted(CONNECTIVITY_DIR.glob(f'te_[0-9][0-9][0-9][0-9]_{TAG}.npz')):
        pid = re.search(r'te_(\d+)_', path.name).group(1)
        if pid not in cohort:
            continue
        with np.load(path) as d:
            te = d['te']
            windows = [str(w) for w in d['windows']]
        if not np.any(te):
            all_zero.append(pid)
        if len(windows) < 2:
            degenerate.append(pid)
    assert len(all_zero) == distribution['all_zero_matrices'], (len(all_zero), distribution)
    assert len(degenerate) == distribution['at_least_one_degenerate_window'], \
        (len(degenerate), distribution)
    return all_zero, sorted(set(degenerate) - set(all_zero))


def pick_sample(distribution, seed, cap):
    all_zero, others = cached_sample(distribution)
    rng = np.random.default_rng(seed)
    n_extra = max(0, cap - len(all_zero))
    extra = ([str(p) for p in rng.choice(others, size=min(n_extra, len(others)),
                                            replace=False)]
             if others and n_extra else [])
    sample = sorted(all_zero) + sorted(extra)
    assert len(sample) <= cap, len(sample)
    return sample, sorted(all_zero), sorted(extra)


def window_matrices(signals, mask, n_ch):
    stride = PARAMS['stride']
    sub, msk = signals[:, ::stride], mask[:, ::stride]
    pairs = [(i, j) for i in range(n_ch) for j in range(n_ch) if i != j]

    def estimate(block, block_mask):
        return np.array([te_pair_masked(block[i], block[j],
                                        block_mask[i] & block_mask[j],
                                        q=PARAMS['q'], k=PARAMS['k'], l=PARAMS['l'],
                                        min_run=PARAMS['min_run'])
                         for i, j in pairs])

    whole = estimate(sub, msk)
    epoch_len = EPOCH_SECONDS * (FS // stride)
    epochs = [e for e in range(0, sub.shape[1] // epoch_len * epoch_len, epoch_len)]
    per_epoch = np.array([estimate(sub[:, s:s + epoch_len], msk[:, s:s + epoch_len])
                          for s in epochs])
    return whole, per_epoch, len(epochs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seed', type=int, default=SEED)
    ap.add_argument('--cap', type=int, default=CAP)
    args = ap.parse_args()
    started = time.perf_counter()

    distribution = json.loads(DISTRIBUTION.read_text())
    sample, all_zero, extra = pick_sample(distribution, args.seed, args.cap)

    rows = []
    for pid in sample:
        signals, _ = load_npz_channels(pid, SIGNAL_DIR)
        mask = load_npz_mask(pid, SIGNAL_DIR)
        whole, per_epoch, n_epochs = window_matrices(signals, mask, signals.shape[0])
        rows.append({
            'patient': pid,
            'whole_window_zero': bool(whole.max() <= NEAR_ZERO),
            'epochs': n_epochs,
            'all_epochs_zero': bool(per_epoch.max() <= NEAR_ZERO),
            'nonzero_epoch_fraction': round(
                float((per_epoch.max(axis=1) > NEAR_ZERO).mean()), 4),
            'mean_epoch_te': round(float(per_epoch.mean()), 6),
        })
        print(f'  [{len(rows)}/{len(sample)}] {pid} '
              f'whole_zero={rows[-1]["whole_window_zero"]} '
              f'all_zero={rows[-1]["all_epochs_zero"]}', flush=True)

    runtime = time.perf_counter() - started
    zero_whole = [r for r in rows if r['whole_window_zero']]
    persist = [r for r in zero_whole if r['all_epochs_zero']]
    verdict = (
        f'The zeros persist under {EPOCH_SECONDS}-second epochs: of the '
        f'{len(zero_whole)} sampled patients whose whole-window estimate is zero, '
        f'{len(persist)} are still zero across every sub-epoch.'
        if rows else
        'No all-zero or degenerate-window patients exist in this cohort, so '
        'there is no zero sample to test under sub-epoch re-estimation.'
    )
    out = {
        'sample_definition': {
            'all_zero_patients': all_zero,
            'random_from_other_degenerate': extra,
            'patients': len(rows),
            'cap': args.cap,
            'seed': args.seed,
            'source': 'cached matrices of the analysis cohort; '
                      'counts asserted against te_distribution_s42.json',
        },
        'params': {**PARAMS, 'epoch_seconds': EPOCH_SECONDS, 'fs': FS,
                   'near_zero_threshold': NEAR_ZERO},
        'counts': {
            'sampled': len(rows),
            'whole_window_zero': len(zero_whole),
            'all_sub_epochs_zero': len(persist),
            'whole_window_non_zero': len(rows) - len(zero_whole),
            'any_non_zero_sub_epoch': len(zero_whole) - len(persist),
            'mean_nonzero_epoch_fraction': round(
                float(np.mean([r['nonzero_epoch_fraction'] for r in zero_whole])), 4)
            if zero_whole else None,
            'mean_epoch_te_over_sample': (round(
                float(np.mean([r['mean_epoch_te'] for r in rows])), 6)
                if rows else None),
        },
        'runtime_seconds': round(runtime, 1),
        'adjustment': None,
        'verdict': verdict,
        'per_patient': rows,
    }
    OUT.write_text(json.dumps(out, indent=2) + '\n')
    print(json.dumps({'counts': out['counts'], 'verdict': verdict,
                      'runtime_seconds': out['runtime_seconds']}, indent=2))
    print('written:', OUT)
    return 0


if __name__ == '__main__':
    sys.exit(main())
