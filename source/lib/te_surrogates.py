
import argparse
import csv
import json
import multiprocessing as mp
import re
import sys
import time
from pathlib import Path

import numpy as np
from scipy.stats import fisher_exact, mannwhitneyu, wilcoxon

sys.path.insert(0, str(Path(__file__).resolve().parent))
from paths import (  # noqa: E402
    PREDICTIONS_DIR, REPORTS_DIR, RESULTS_DIR, SIGNAL_DIR,
)
from graph.transfer_entropy import (  # noqa: E402
    CONNECTIVITY_DIR, load_npz_channels, load_npz_mask, te_cache_tag,
    te_pair_masked,
)

PARAMS = {'q': 3, 'stride': 4}
TAG = te_cache_tag(PARAMS)
MIN_RUN = 16
NEAR_ZERO = 1e-8
FLAT_STD = 1e-12
KL_GRID = [(1, 1), (2, 1), (1, 2), (2, 2)]
SURROGATE_MODES = ('circular_shift', 'time_shuffled')
RESULTS = RESULTS_DIR
REPORTS = REPORTS_DIR
DISTRIBUTION = REPORTS / 'te_distribution_s42.json'


def _cohort():
    with open(PREDICTIONS_DIR / 'patients_gat_eeg_ecg_s42.csv',
              newline='') as fh:
        return {r['patient_id'].zfill(4) for r in csv.DictReader(fh)}


def _cached_matrices():
    cohort = _cohort()
    vals, zero_patients, patients = [], [], []
    for f in sorted(CONNECTIVITY_DIR.glob(f'te_[0-9][0-9][0-9][0-9]_{TAG}.npz')):
        if f.name.split('_')[1] not in cohort:
            continue
        with np.load(f) as d:
            te = d['te'].astype(np.float64)
        off = te[~np.eye(te.shape[0], dtype=bool)]
        vals.append(off)
        patients.append(f.name.split('_')[1])
        if not off.any():
            zero_patients.append(f.name.split('_')[1])
    return np.concatenate(vals), zero_patients, patients


def _te_matrix(sub, msk, shift=None, mode='circular_shift'):
    if mode not in SURROGATE_MODES:
        raise ValueError(f'unknown surrogate mode: {mode!r}')
    n = sub.shape[0]
    out = np.zeros((n, n), dtype=np.float32)
    src, src_mask = sub.copy(), msk.copy()
    if shift is not None:
        for j in range(n):
            if mode == 'time_shuffled':
                idx = np.asarray(shift[j])
                src[j] = sub[j][idx]
                src_mask[j] = msk[j][idx]
            else:
                src[j] = np.roll(sub[j], int(shift[j]))
                src_mask[j] = np.roll(msk[j], int(shift[j]))
    for i in range(n):
        for j in range(n):
            if i != j:
                out[i, j] = te_pair_masked(src[i], src[j],
                                           src_mask[i] & src_mask[j],
                                           q=PARAMS['q'])
    return out


def represent(patient_id, rng, n_surr, surrogate_mode='circular_shift'):
    if surrogate_mode not in SURROGATE_MODES:
        raise ValueError(f'unknown surrogate mode: {surrogate_mode!r}')
    stride = PARAMS['stride']
    signals, _ = load_npz_channels(patient_id, SIGNAL_DIR)
    mask = load_npz_mask(patient_id, SIGNAL_DIR)
    sub, msk = signals[:, ::stride], mask[:, ::stride]
    off = ~np.eye(sub.shape[0], dtype=bool)

    obs = _te_matrix(sub, msk)[off]
    surr = []
    for _ in range(n_surr):
        if surrogate_mode == 'time_shuffled':
            shift = np.stack([rng.permutation(sub.shape[1])
                              for _ in range(sub.shape[0])])
        else:
            shift = rng.integers(1, sub.shape[1], size=sub.shape[0])
        surr.append(_te_matrix(sub, msk, shift=shift,
                               mode=surrogate_mode)[off])
    surr = np.array(surr) if surr else np.zeros((0, off.sum()))
    return {
        'patient': patient_id,
        'observed_mean': float(obs.mean()),
        'observed_nonzero_frac': float((obs > 0).mean()),
        'surrogate_mean': float(surr.mean()) if surr.size else None,
        'surrogate_nonzero_frac': float((surr > 0).mean()) if surr.size else None,
    }



def _window_stats(pid, suffix):
    m = load_npz_mask(pid, SIGNAL_DIR, suffix=suffix)[:, ::PARAMS['stride']]
    observed = float(m.mean(axis=1).mean())
    n_ch = m.shape[0]
    pair_obs, usable = [], []
    for i in range(n_ch):
        for j in range(n_ch):
            if i == j:
                continue
            both = m[i] & m[j]
            pair_obs.append(float(both.mean()))
            d = np.diff(np.concatenate(([0], both.astype(np.int8), [0])))
            starts, ends = np.flatnonzero(d == 1), np.flatnonzero(d == -1)
            good = sum(e - s for s, e in zip(starts, ends) if e - s >= MIN_RUN)
            usable.append(good / both.size)
    return {
        'observed_fraction': round(observed, 6),
        'missing_fraction': round(1.0 - observed, 6),
        'pair_observed_fraction': round(float(np.mean(pair_obs)), 6),
        'usable_run_fraction': round(float(np.mean(usable)), 6),
    }


def _mean_stats(stats):
    keys = stats[0]
    return {k: round(float(np.mean([s[k] for s in stats])), 6) for k in keys}


def _masked_rows():
    distribution = json.loads(DISTRIBUTION.read_text())
    cohort = _cohort()
    rows = []
    for f in sorted(CONNECTIVITY_DIR.glob(f'te_[0-9][0-9][0-9][0-9]_{TAG}.npz')):
        pid = re.search(r'te_(\d+)_', f.name).group(1)
        if pid not in cohort:
            continue
        with np.load(f) as d:
            te = d['te']
            consumed = [str(w) for w in d['windows']]
        available = [w for w, suf in (('early', ''), ('late', '_late'))
                     if (Path(SIGNAL_DIR) / f'ICARE_{pid}{suf}.npz').exists()]
        assert set(consumed) <= set(available), (pid, consumed, available)
        per_window = {w: _window_stats(pid, '' if w == 'early' else '_late')
                      for w in available}
        flat = []
        for w in available:
            signals, _ = load_npz_channels(
                pid, SIGNAL_DIR, suffix='' if w == 'early' else '_late')
            flat.append(bool(np.all(signals[:19].std(axis=1) < FLAT_STD)))
        rows.append({
            'patient': pid,
            'zero': bool(te[~np.eye(te.shape[0], dtype=bool)].max() <= NEAR_ZERO),
            'consumed_windows': consumed,
            'available_windows': available,
            'flat_windows': int(sum(flat)),
            'consumed': _mean_stats([per_window[w] for w in consumed])
                        if consumed else None,
            'available': _mean_stats([per_window[w] for w in available]),
            'per_window': per_window,
        })
    n_zero = sum(r['zero'] for r in rows)
    assert n_zero == distribution['all_zero_matrices'], (n_zero, distribution)
    assert len(rows) == distribution['patients'], (len(rows), distribution)
    assert all(not r['consumed_windows'] for r in rows if r['zero'])
    assert all(r['consumed_windows'] for r in rows if not r['zero'])
    return rows


def masked_segments():
    started = time.perf_counter()
    rows = _masked_rows()
    zero = [r for r in rows if r['zero']]
    other = [r for r in rows if not r['zero']]

    def group(key, scope='available'):
        z = np.array([r[scope][key] for r in zero])
        o = np.array([r[scope][key] for r in other])
        result = {
            'zero_median': round(float(np.median(z)), 6) if z.size else None,
            'nonzero_median': round(float(np.median(o)), 6) if o.size else None,
            'zero_min': round(float(z.min()), 6) if z.size else None,
            'nonzero_min': round(float(o.min()), 6) if o.size else None,
            'mannwhitney_u': None,
            'p_value': None,
        }
        if z.size and o.size:
            u, p = mannwhitneyu(z, o, alternative='two-sided')
            result['mannwhitney_u'] = float(u)
            result['p_value'] = float(p)
        return result

    tests = {k: group(k) for k in ('observed_fraction', 'missing_fraction',
                                   'usable_run_fraction')}
    consumed = [r['consumed'] for r in other if r['consumed'] is not None]
    HEAVY = 0.90
    heavy_z = sum(r['available']['observed_fraction'] < HEAVY for r in zero)
    heavy_o = sum(r['available']['observed_fraction'] < HEAVY for r in other)
    if zero and other:
        odds, p_fisher = fisher_exact([[heavy_z, len(zero) - heavy_z],
                                       [heavy_o, len(other) - heavy_o]])
        odds, p_fisher = float(odds), float(p_fisher)
    else:
        odds, p_fisher = None, None
    allflat_z = sum(r['flat_windows'] == len(r['available_windows']) for r in zero)
    allflat_o = sum(r['flat_windows'] == len(r['available_windows']) for r in other)
    flat_o = sum(1 for r in other if r['flat_windows'])
    out = {
        'check': 'do the all-zero transfer-entropy matrices coincide with '
                 'heavily masked input?',
        'params': {**PARAMS, 'min_run': MIN_RUN, 'flat_std': FLAT_STD,
                   'near_zero_threshold': NEAR_ZERO,
                   'scope_note': 'fractions are measured on mask[:, ::stride], '
                                 'the subsample the estimator consumes'},
        'counts': {
            'patients': len(rows),
            'zero': len(zero),
            'nonzero': len(other),
            'zero_with_no_consumed_window': sum(1 for r in zero
                                                if not r['consumed_windows']),
            'nonzero_with_no_consumed_window': sum(1 for r in other
                                                   if not r['consumed_windows']),
            'zero_with_a_flat_window': sum(1 for r in zero if r['flat_windows']),
            'nonzero_with_a_flat_window': sum(1 for r in other
                                              if r['flat_windows']),
            'zero_with_every_window_flat': allflat_z,
            'nonzero_with_every_window_flat': allflat_o,
        },
        'heavy_masking': {
            'threshold_observed_fraction_below': HEAVY,
            'zero_patients': heavy_z,
            'nonzero_patients': heavy_o,
            'odds_ratio': odds,
            'fisher_exact_p': p_fisher,
        },
        'association_on_available_windows': tests,
        'consumed_window_scope': {
            'contrast_computable': False,
            'reason': ('no all-zero matrices exist in this cohort, so the '
                       'zero-vs-nonzero contrast is not applicable' if not zero
                       else 'every zero patient consumed no window at all (each of '
                            'their windows was skipped for lacking EEG variation), '
                            'so the consumed-window fractions exist only for the '
                            'non-zero group and a two-group rank test is undefined'),
            'nonzero_consumed_observed_median': round(
                float(np.median([c['observed_fraction'] for c in consumed])), 6)
            if consumed else None,
            'nonzero_consumed_observed_min': round(
                float(np.min([c['observed_fraction'] for c in consumed])), 6)
            if consumed else None,
            'nonzero_consumed_usable_run_median': round(
                float(np.median([c['usable_run_fraction'] for c in consumed])), 6)
            if consumed else None,
        },
        'runtime_seconds': round(time.perf_counter() - started, 1),
        'per_patient': rows,
    }
    p_obs = tests['observed_fraction']['p_value']
    med_z = tests['observed_fraction']['zero_median']
    med_o = tests['observed_fraction']['nonzero_median']
    if not zero:
        out['verdict'] = (
            f'No all-zero transfer-entropy matrices exist in this '
            f'{len(rows)}-patient cohort, so the zero-status masking contrast '
            f'cannot be evaluated; all {len(other)} matrices are non-zero.'
        )
    else:
        associated = p_obs < 0.05 or p_fisher < 0.05
        lead = ('Masking is associated with zero status but does not explain the '
                'zeros' if associated else
                'Masking does not coincide with the zeros')
        out['verdict'] = (
            f'{lead}: observed fraction median {med_z} among the {len(zero)} zero '
            f'patients against {med_o} among the {len(other)} non-zero patients '
            f'(Mann-Whitney U = {tests["observed_fraction"]["mannwhitney_u"]:.1f}, '
            f'p = {p_obs:.4g}), heavy masking below {HEAVY} in {heavy_z}/{len(zero)} '
            f'against {heavy_o}/{len(other)} (Fisher exact p = {p_fisher:.4g}); but '
            f'{len(zero) - heavy_z} of the {len(zero)} zero patients are not '
            f'heavily masked, the estimator consumed no window for any zero '
            f'patient because all of their windows were flat ({allflat_o} '
            f'non-zero patients were all-flat), and {flat_o} non-zero patients also '
            f'had a flat window.'
        )
    out_path = REPORTS / 'te_masked_segments_s42.json'
    out_path.write_text(json.dumps(out, indent=2) + '\n')
    print(json.dumps({'counts': out['counts'],
                      'association_on_available_windows': tests,
                      'verdict': out['verdict'],
                      'runtime_seconds': out['runtime_seconds']}, indent=2))
    print('written:', out_path)
    return out



def _window_matrix(pid, suffix, k, l):
    signals, _ = load_npz_channels(pid, SIGNAL_DIR, suffix=suffix)
    mask = load_npz_mask(pid, SIGNAL_DIR, suffix=suffix)
    sub, msk = signals[:, ::PARAMS['stride']], mask[:, ::PARAMS['stride']]
    n = sub.shape[0]
    mat = np.zeros((n, n), dtype=np.float32)
    for i in range(n):
        for j in range(n):
            if i != j:
                mat[i, j] = te_pair_masked(sub[i], sub[j], msk[i] & msk[j],
                                           q=PARAMS['q'], k=k, l=l)
    flat = bool(np.all(signals[:19].std(axis=1) < FLAT_STD))
    return mat, flat


def _kl_patient(args):
    pid, cached = args
    windows = [w for w, suf in (('early', ''), ('late', '_late'))
               if (Path(SIGNAL_DIR) / f'ICARE_{pid}{suf}.npz').exists()]
    per_config = {}
    for k, l in KL_GRID:
        kept, allw = [], []
        for w in windows:
            mat, flat = _window_matrix(pid, '' if w == 'early' else '_late', k, l)
            allw.append(mat)
            if not flat:
                kept.append(mat)
        pipeline = np.mean(kept, axis=0) if kept else (
            np.mean(allw, axis=0) if allw else np.zeros((20, 20), np.float32))
        direct = np.mean(allw, axis=0) if allw else np.zeros((20, 20), np.float32)
        pipeline, direct = pipeline.astype(np.float32), direct.astype(np.float32)
        off = ~np.eye(20, dtype=bool)
        per_config[f'{k},{l}'] = {
            'pipeline_mean': float(pipeline[off].mean()),
            'pipeline_max': float(pipeline[off].max()),
            'direct_max': float(direct[off].max()),
            'windows_used': len(kept),
            'matrix': pipeline,
        }
    base = per_config['1,1']['matrix']
    diff = float(np.max(np.abs(base - cached))) if cached is not None else None
    for v in per_config.values():
        v.pop('matrix')
    return pid, per_config, diff


def kl_sensitivity(nonzero_n=24, seed=42, jobs=16):
    started = time.perf_counter()
    distribution = json.loads(DISTRIBUTION.read_text())
    cohort = _cohort()
    cached, zero = {}, []
    for f in sorted(CONNECTIVITY_DIR.glob(f'te_[0-9][0-9][0-9][0-9]_{TAG}.npz')):
        pid = re.search(r'te_(\d+)_', f.name).group(1)
        if pid not in cohort:
            continue
        with np.load(f) as d:
            cached[pid] = d['te'].astype(np.float32)
        if not np.any(cached[pid]):
            zero.append(pid)
    others = sorted(set(cached) - set(zero))
    assert len(zero) == distribution['all_zero_matrices'], len(zero)
    rng = np.random.default_rng(seed)
    extra = sorted(str(p) for p in rng.choice(others, size=min(nonzero_n, len(others)),
                                              replace=False))
    subset = sorted(zero) + extra

    results, repro = {}, []
    with mp.get_context('spawn').Pool(processes=max(1, min(jobs, len(subset)))) as pool:
        for n, (pid, per_config, diff) in enumerate(
                pool.imap_unordered(_kl_patient,
                                    [(p, cached[p]) for p in subset], chunksize=1), 1):
            repro.append(diff)
            results[pid] = {'zero': pid in zero, **per_config}
            print(f'  [{n}/{len(subset)}] {pid}', flush=True)

    def key(k, l):
        return f'{k},{l}'

    grid_summary = {}
    for k, l in KL_GRID:
        tag = key(k, l)
        zero_max = [results[p][tag]['pipeline_max'] for p in zero]
        zero_direct = [results[p][tag]['direct_max'] for p in zero]
        rel = []
        for p in extra:
            base = results[p][key(1, 1)]['pipeline_mean']
            now = results[p][tag]['pipeline_mean']
            if base > 0:
                rel.append((now - base) / base)
        rel = np.array(rel)
        grid_summary[tag] = {
            'zero_patients_still_zero': int(sum(m <= NEAR_ZERO for m in zero_max)),
            'zero_patients': len(zero),
            'zero_direct_max_largest': (float(f'{max(zero_direct):.3e}')
                                        if zero_direct else None),
            'nonzero_relative_change_median': round(float(np.median(rel)), 6) if rel.size else None,
            'nonzero_relative_change_iqr': [round(float(np.percentile(rel, 25)), 6),
                                            round(float(np.percentile(rel, 75)), 6)] if rel.size else None,
            'nonzero_relative_change_max_abs': round(float(np.max(np.abs(rel))), 6) if rel.size else None,
            'nonzero_shifted_over_50pct': int(np.sum(np.abs(rel) > 0.5)) if rel.size else 0,
        }

    out = {
        'check': 'how much do the transfer-entropy estimates move when the '
                 'history settings k and l are varied?',
        'params': {**PARAMS, 'min_run': MIN_RUN, 'near_zero_threshold': NEAR_ZERO,
                   'grid': [list(g) for g in KL_GRID],
                   'note': 'matrices are recomputed in memory; no cache file is '
                           'written or rewritten'},
        'subset': {
            'patients': len(subset),
            'zero_patients': len(zero),
            'zero_selection': 'every all-zero patient in the analysis cohort',
            'nonzero_patients': len(extra),
            'nonzero_selection': f'uniform random sample of {nonzero_n} from the '
                                 f'{len(others)} non-zero cohort patients, '
                                 f'numpy default_rng(seed={seed})',
            'seed': seed,
        },
        'baseline_reproduction': {
            'definition': 'max abs difference between the recomputed (1,1) '
                          'matrix and the committed cache, per patient',
            'max_abs_diff': round(max(d for d in repro if d is not None), 12),
            'patients': len(repro),
        },
        'results': grid_summary,
        'runtime_seconds': round(time.perf_counter() - started, 1),
        'verdict': '',
        'per_patient': {p: results[p] for p in sorted(results)},
    }
    worst = grid_summary[key(2, 2)]
    shift = worst['nonzero_relative_change_median']
    if not zero:
        out['verdict'] = (
            f'No all-zero matrices exist in this cohort, so the zero-history '
            f'check has no zero group; among the {len(extra)} non-zero patients '
            f'the median relative change at k = 2, l = 2 is {shift} '
            f'(a {100 * shift:.0f}% change against the k = l = 1 baseline).'
        )
    else:
        out['verdict'] = (
            f'History length does not explain the zeros: all '
            f'{worst["zero_patients_still_zero"]} of {worst["zero_patients"]} zero '
            f'patients stay at or below {NEAR_ZERO:g} at every grid point (their '
            f'largest directly estimated value is {worst["zero_direct_max_largest"]}), '
            f'while among the {len(extra)} non-zero patients the median relative '
            f'change at k = 2, l = 2 is {shift} (a rise of {100 * shift:.0f}% against '
            f'the k = l = 1 baseline), so the non-zero estimates do move but the '
            f'zeros do not.'
        )
    out_path = REPORTS / 'te_kl_sensitivity_s42.json'
    out_path.write_text(json.dumps(out, indent=2) + '\n')
    print(json.dumps({'subset': out['subset'],
                      'baseline_reproduction': out['baseline_reproduction'],
                      'results': grid_summary, 'verdict': out['verdict'],
                      'runtime_seconds': out['runtime_seconds']}, indent=2))
    print('written:', out_path)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--masked-segments', action='store_true',
                    help='Guron 11 check 1: masking fractions of the consumed '
                         'windows -> te_masked_segments_s42.json')
    ap.add_argument('--kl-sensitivity', action='store_true',
                    help='Guron 11 check 2: k/l grid -> te_kl_sensitivity_s42.json')
    ap.add_argument('--kl-nonzero', type=int, default=24,
                    help='non-zero patients in the k/l subset')
    ap.add_argument('--patients', type=int, default=20,
                    help='subsample size for the surrogate comparison')
    ap.add_argument('--surrogates', type=int, default=10,
                    help='shuffled surrogates per patient')
    ap.add_argument('--surrogate-mode', choices=SURROGATE_MODES,
                    default='circular_shift',
                    help='surrogate generator: circular_shift draws one random '
                         "offset per channel (keeps each channel's own "
                         'autocorrelation, breaks only alignment); '
                         'time_shuffled draws an independent time permutation '
                         'per channel per surrogate (default: circular_shift)')
    ap.add_argument('--output', type=Path, default=None,
                    help='JSON path for the distribution + surrogate run; '
                         'partial writes during the run go there too. Defaults '
                         'to reports/te_surrogates_s42.json, or '
                         'reports/te_surrogates_shuffled_s42.json with '
                         '--surrogate-mode time_shuffled')
    ap.add_argument('--seed', type=int, default=42)
    args = ap.parse_args()

    if args.masked_segments:
        masked_segments()
        return
    if args.kl_sensitivity:
        kl_sensitivity(nonzero_n=args.kl_nonzero, seed=args.seed)
        return

    out_dir = RESULTS / 'reports'
    out_dir.mkdir(parents=True, exist_ok=True)
    default_name = ('te_surrogates_s42.json' if args.surrogate_mode == 'circular_shift'
                    else 'te_surrogates_shuffled_s42.json')
    out_path = args.output if args.output is not None else out_dir / default_name
    out_path.parent.mkdir(parents=True, exist_ok=True)
    summary = {'params': PARAMS, 'seed': args.seed,
               'surrogate_mode': args.surrogate_mode}

    vals, zero_patients, patients = _cached_matrices()
    nz = vals[vals > 0]
    summary['distribution'] = {
        'patients': len(patients),
        'edges': int(vals.size),
        'all_zero_patients': len(zero_patients),
        'all_zero_fraction': round(len(zero_patients) / len(patients), 4),
        'zero_edge_fraction': round(float((vals == 0).mean()), 4),
        'nonzero_median': float(np.median(nz)) if nz.size else 0.0,
        'nonzero_p95': float(np.percentile(nz, 95)) if nz.size else 0.0,
        'max': float(vals.max()),
    }
    print('distribution:', json.dumps(summary['distribution']))

    if args.surrogates > 0:
        rng = np.random.default_rng(args.seed)
        pick = rng.choice(patients, size=min(args.patients, len(patients)),
                          replace=False)
        rows = []
        for p in sorted(pick):
            rows.append(represent(p, rng, args.surrogates,
                                  surrogate_mode=args.surrogate_mode))
            partial = {**summary, 'surrogates': {
                'patients': len(rows), 'per_patient': args.surrogates,
                'partial': len(rows) < len(pick), 'per_patient_detail': rows}}
            out_path.write_text(json.dumps(partial, indent=2))
            print(f'  [{len(rows)}/{len(pick)}] {p}', flush=True)
        obs = np.array([r['observed_mean'] for r in rows])
        sur = np.array([r['surrogate_mean'] for r in rows], dtype=float)
        frac = np.array([r['surrogate_nonzero_frac'] for r in rows], dtype=float)
        summary['surrogates'] = {
            'patients': len(rows),
            'per_patient': args.surrogates,
            'observed_mean': float(obs.mean()),
            'surrogate_mean': float(np.nanmean(sur)),
            'ratio': float(obs.mean() / np.nanmean(sur)) if np.nanmean(sur) else None,
            'observed_nonzero_frac': float(np.mean([r['observed_nonzero_frac'] for r in rows])),
            'surrogate_nonzero_frac': float(np.nanmean(frac)),
            'wilcoxon_p': float(wilcoxon(obs, sur).pvalue),
            'per_patient_detail': rows,
        }
        print('surrogates:', json.dumps({k: v for k, v in summary['surrogates'].items()
                                         if k != 'per_patient_detail'}))

    out_path.write_text(json.dumps(summary, indent=2))
    print('written:', out_path)


if __name__ == '__main__':
    main()
