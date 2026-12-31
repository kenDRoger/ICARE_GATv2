from __future__ import annotations

import csv
import glob
import json
import re
import sys
from pathlib import Path

import numpy as np

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from paths import (  # noqa: E402
    CONNECTIVITY_DIR, PLOTS_DIR, PREDICTIONS_DIR, REPORTS_DIR,
)
from graph.transfer_entropy import te_cache_tag  # noqa: E402

CONN = CONNECTIVITY_DIR
PLOTS = PLOTS_DIR
PRED = PREDICTIONS_DIR / 'patients_gat_eeg_ecg_s42.csv'
REPORT = REPORTS_DIR / 'te_distribution_s42.json'
SURR = REPORTS_DIR / 'te_surrogates_s42.json'
SURR_SHUFFLED = REPORTS_DIR / 'te_surrogates_shuffled_s42.json'
TAG = te_cache_tag({'q': 3, 'stride': 4})
NEAR_ZERO = 1e-8


def load():
    cohort = {r['patient_id'].strip().zfill(4)
              for r in csv.DictReader(PRED.open())}
    out = {}
    for path in sorted(glob.glob(str(CONN / f'te_*_{TAG}.npz'))):
        name = Path(path).name
        if name.startswith('te_agg'):
            continue
        pid = re.search(r'te_(\d+)_', name).group(1)
        data = np.load(path)
        out[pid] = (data['te'].astype(float),
                    tuple(sorted(str(w) for w in data['windows'])))
    missing = cohort - set(out)
    if missing:
        raise SystemExit(f'missing v3 caches for {len(missing)} cohort patients: {sorted(missing)[:5]}')
    return cohort, out


def stats(cohort, store):
    mats = [store[p][0] for p in sorted(cohort)]
    zf = np.array([(m == 0).mean() for m in mats])
    mx = np.array([m.max() for m in mats])
    all_zero = int(sum(np.all(m == 0) for m in mats))
    near_zero = int((mx <= NEAR_ZERO).sum())
    mean_mat = np.mean(mats, axis=0)
    off_diag = mean_mat[~np.eye(mean_mat.shape[0], dtype=bool)]
    used = [store[p][1] for p in sorted(cohort)]
    return {
        'patients': len(mats),
        'mean_zero_fraction': round(float(zf.mean()), 4),
        'median_zero_fraction': round(float(np.median(zf)), 4),
        'all_zero_matrices': all_zero,
        'max_te_at_or_below_1e_8': near_zero,
        'mean_matrix_smallest_non_zero': round(float(off_diag[off_diag > 0].min()), 4),
        'windows_both': sum(len(w) == 2 for w in used),
        'windows_early_only': sum(w == ('early',) for w in used),
        'windows_late_only': sum(w == ('late',) for w in used),
        'windows_none': sum(len(w) == 0 for w in used),
        'at_least_one_degenerate_window': sum(len(w) < 2 for w in used),
    }


def plot_distribution(cohort, store, out):
    pids = sorted(cohort)
    per_patient_max = np.array([store[p][0].max() for p in pids])
    pooled = np.concatenate([store[p][0][~np.eye(20, dtype=bool)] for p in pids])
    n_zero = int((per_patient_max <= NEAR_ZERO).sum())

    surr = json.loads(SURR.read_text())['surrogates']
    surr_shf = json.loads(SURR_SHUFFLED.read_text())['surrogates']
    obs_d = [r['observed_mean'] for r in surr['per_patient_detail']]
    circ_d = [r['surrogate_mean'] for r in surr['per_patient_detail']]
    shf_d = [r['surrogate_mean'] for r in surr_shf['per_patient_detail']]

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    ax = axes[0]
    shown = per_patient_max[per_patient_max > 0]
    ax.hist(shown, bins=60, color='#3b5b92', edgecolor='white', linewidth=0.4)
    ax.set_yscale('log')
    ax.set_xlabel('Maximum transfer entropy in the patient matrix')
    ax.set_ylabel('Patients (log scale)')
    ax.set_title(f'Per-patient maximum, {len(pids)} patients')
    ax.annotate(f'{n_zero} patients at or below 1×10⁻⁸\n(no usable window, matrix all zero)',
                xy=(0.97, 0.95), xycoords='axes fraction', ha='right', va='top',
                fontsize=8.5, bbox=dict(boxstyle='round,pad=0.35', fc='#f4f4f4', ec='#bbbbbb'))

    ax = axes[1]
    shown_e = pooled[pooled > 0]
    ax.hist(shown_e, bins=80, color='#7a9a5b', edgecolor='white', linewidth=0.4)
    ax.set_yscale('log')
    ax.set_xlabel('Directed off-diagonal edge transfer entropy')
    ax.set_ylabel('Edges (log scale)')
    ax.set_title(f'Pooled estimates, {pooled.size:,} edges')
    ax.annotate(f'median {np.median(shown_e):.4f}\n{int((pooled == 0).sum()):,} of {pooled.size:,} edges are zero',
                xy=(0.97, 0.95), xycoords='axes fraction', ha='right', va='top',
                fontsize=8.5, bbox=dict(boxstyle='round,pad=0.35', fc='#f4f4f4', ec='#bbbbbb'))

    ax = axes[2]
    bins = np.linspace(0, max(obs_d + circ_d + shf_d) * 1.05, 26)
    ax.hist(obs_d, bins=bins, color='#3b5b92', alpha=0.6, edgecolor='white',
            linewidth=0.4, label='Observed')
    ax.hist(circ_d, bins=bins, color='#7a9a5b', alpha=0.6, edgecolor='white',
            linewidth=0.4, label='Circular-shift surrogate')
    ax.hist(shf_d, bins=bins, color='#b07a3b', alpha=0.6, edgecolor='white',
            linewidth=0.4, label='Time-shuffled surrogate')
    ax.set_yscale('log')
    ax.set_xlabel('Mean off-diagonal transfer entropy per patient')
    ax.set_ylabel('Patients (log scale)')
    ax.set_title(f'Per-patient mean TE against surrogates, {len(obs_d)} patients')
    ax.legend(fontsize=7.5, loc='upper right')
    ax.annotate(f'mean TE: observed {surr["observed_mean"]:.4f}\n'
                f'circular {surr["surrogate_mean"]:.4f} '
                f'(ratio {surr["ratio"]:.3f}, p = {surr["wilcoxon_p"]:.2e})\n'
                f'time-shuffled {surr_shf["surrogate_mean"]:.4f} '
                f'(ratio {surr_shf["ratio"]:.3f}, p = {surr_shf["wilcoxon_p"]:.2e})',
                xy=(0.5, 0.72), xycoords='axes fraction', ha='center', va='top',
                fontsize=8, bbox=dict(boxstyle='round,pad=0.35', fc='#f4f4f4', ec='#bbbbbb'))

    fig.suptitle('Distribution of the transfer-entropy estimates', fontsize=11)
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)


def plot_sparsity(cohort, store, out, s):
    pids = sorted(cohort)
    zf = np.array([(store[p][0] == 0).mean() for p in pids])
    mx = np.array([store[p][0].max() for p in pids])

    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    ax = axes[0]
    ax.hist(zf, bins=40, color='#3b5b92', edgecolor='white', linewidth=0.4)
    ax.axvline(s['mean_zero_fraction'], color='#b03030', linestyle='--', linewidth=1.2,
               label=f"mean {s['mean_zero_fraction']:.3f}")
    ax.axvline(s['median_zero_fraction'], color='#303030', linestyle=':', linewidth=1.2,
               label=f"median {s['median_zero_fraction']:.3f}")
    ax.set_xlabel('Fraction of zero entries in the matrix')
    ax.set_ylabel('Patients')
    ax.legend(fontsize=8)
    ax.set_title('Per-matrix zero fraction')

    ax = axes[1]
    ax.hist(np.log10(np.maximum(mx[mx > 0], 1e-12)), bins=50, color='#7a9a5b',
            edgecolor='white', linewidth=0.4)
    ax.axvline(np.log10(NEAR_ZERO), color='#b03030', linestyle='--', linewidth=1.2,
               label=f'1×10⁻⁸: {s["max_te_at_or_below_1e_8"]} patients')
    ax.set_xlabel('log₁₀ of the maximum transfer entropy')
    ax.set_ylabel('Patients')
    ax.legend(fontsize=8)
    ax.set_title('Maximum per patient')

    ax = axes[2]
    mean_mat = np.mean([store[p][0] for p in pids], axis=0)
    im = ax.imshow(mean_mat, cmap='viridis')
    ax.set_xlabel('To node')
    ax.set_ylabel('From node')
    ax.set_title('Cohort-mean matrix')
    fig.colorbar(im, ax=ax, fraction=0.046)

    fig.suptitle('Transfer-entropy sparsity across the analysis cohort', fontsize=11)
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)


def main():
    cohort, store = load()
    s = stats(cohort, store)
    PLOTS.mkdir(parents=True, exist_ok=True)
    plot_distribution(cohort, store, PLOTS / 'te_distribution_s42.png')
    plot_sparsity(cohort, store, PLOTS / 'te_sparsity.png', s)
    REPORT.write_text(json.dumps(s, indent=2) + '\n')
    print(json.dumps(s, indent=2))
    print('wrote', PLOTS / 'te_distribution_s42.png')
    print('wrote', PLOTS / 'te_sparsity.png')
    print('wrote', REPORT)


if __name__ == '__main__':
    main()
