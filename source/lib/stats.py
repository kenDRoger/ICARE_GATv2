import argparse
import json
import logging

import numpy as np
from scipy.stats import norm, rankdata

import evaluate
from paths import PREDICTIONS_DIR, REPORTS_DIR
from utils import compute_metrics, save_json

log = logging.getLogger('icare_model.stats')

SEED = 42
N_BOOT = 1000



def _auc(y, p):
    y = np.asarray(y, dtype=int)
    p = np.asarray(p, dtype=float)
    n_pos = int((y == 1).sum())
    n_neg = int((y == 0).sum())
    if n_pos == 0 or n_neg == 0:
        return float('nan')
    ranks = rankdata(p)
    r_sum = float(ranks[y == 1].sum())
    return (r_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def delong_test(y, p1, p2):
    y = np.asarray(y, dtype=int)
    p1 = np.asarray(p1, dtype=float)
    p2 = np.asarray(p2, dtype=float)
    if p1.size != p2.size:
        raise ValueError('p1 (%d) and p2 (%d) must have the same length'
                         % (p1.size, p2.size))
    if y.size != p1.size:
        raise ValueError('labels (%d) and scores (%d) must have the same '
                         'length' % (y.size, p1.size))
    out = {'auc1': None, 'auc2': None, 'diff': None, 'var_diff': None,
           'se_diff': None, 'z': None, 'p_two_sided': None,
           'n_pos': int((y == 1).sum()), 'n_neg': int((y == 0).sum())}
    pos = np.where(y == 1)[0]
    neg = np.where(y == 0)[0]
    n_pos, n_neg = pos.size, neg.size
    if n_pos == 0 or n_neg == 0 or n_pos < 2 or n_neg < 2:
        return out

    def placements(p):
        pp, pn = p[pos], p[neg]
        gr = pp[:, None] > pn[None, :]
        eq = pp[:, None] == pn[None, :]
        v10 = (gr.sum(axis=1) + 0.5 * eq.sum(axis=1)) / n_neg
        v01 = (gr.sum(axis=0) + 0.5 * eq.sum(axis=0)) / n_pos
        return v10, v01

    v10_1, v01_1 = placements(p1)
    v10_2, v01_2 = placements(p2)
    auc1 = float(v10_1.mean())
    auc2 = float(v10_2.mean())
    diff = auc1 - auc2

    s10 = np.cov(np.stack([v10_1, v10_2], axis=0))
    s01 = np.cov(np.stack([v01_1, v01_2], axis=0))
    var_diff = ((s10[0, 0] + s10[1, 1] - 2.0 * s10[0, 1]) / n_pos
                + (s01[0, 0] + s01[1, 1] - 2.0 * s01[0, 1]) / n_neg)
    if not np.isfinite(var_diff) or var_diff <= 0.0:
        if abs(diff) < 1e-12:
            z = 0.0
            p = 1.0
        else:
            z, p = None, None
    else:
        se = float(np.sqrt(var_diff))
        z = float(diff / se)
        p = float(2.0 * (1.0 - norm.cdf(abs(z))))
    out.update({'auc1': auc1, 'auc2': auc2, 'diff': diff,
                'var_diff': float(var_diff) if np.isfinite(var_diff) else None,
                'se_diff': (None if not np.isfinite(var_diff) or var_diff <= 0.0
                            else float(np.sqrt(var_diff))),
                'z': z, 'p_two_sided': p})
    return out


def _stratified_resample(y, rng):
    pos = np.where(y == 1)[0]
    neg = np.where(y == 0)[0]
    return np.concatenate([rng.choice(pos, size=pos.size, replace=True),
                           rng.choice(neg, size=neg.size, replace=True)])


def bootstrap_auc_diff_ci(y, p1, p2, n_boot=N_BOOT, seed=SEED):
    y = np.asarray(y, dtype=int)
    p1 = np.asarray(p1, dtype=float)
    p2 = np.asarray(p2, dtype=float)
    if np.unique(y).size < 2:
        return None
    rng = np.random.default_rng(seed)
    vals = np.empty(n_boot, dtype=float)
    for i in range(n_boot):
        idx = _stratified_resample(y, rng)
        vals[i] = _auc(y[idx], p1[idx]) - _auc(y[idx], p2[idx])
    return {
        'lo': float(np.percentile(vals, 2.5)),
        'hi': float(np.percentile(vals, 97.5)),
        'mean': float(vals.mean()),
        'sd': float(vals.std(ddof=1)),
        'n_boot': int(n_boot),
    }


def bootstrap_auc_ci(y, p, n_boot=N_BOOT, seed=SEED):
    y = np.asarray(y, dtype=int)
    p = np.asarray(p, dtype=float)
    if np.unique(y).size < 2:
        return None
    rng = np.random.default_rng(seed)
    vals = np.empty(n_boot, dtype=float)
    for i in range(n_boot):
        idx = _stratified_resample(y, rng)
        vals[i] = _auc(y[idx], p[idx])
    return {
        'lo': float(np.percentile(vals, 2.5)),
        'hi': float(np.percentile(vals, 97.5)),
        'mean': float(vals.mean()),
        'sd': float(vals.std(ddof=1)),
        'n_boot': int(n_boot),
    }


def holm_pvalues(p_values):
    p = np.asarray(p_values, dtype=float)
    n = p.size
    out = np.empty(n, dtype=float)
    order = np.argsort(p)
    running = 0.0
    for rank, j in enumerate(order):
        adj = min(1.0, max((n - rank) * p[j], running))
        out[j] = adj
        running = adj
    return out.tolist()


def align_pair(pids_a, probs_a, pids_b, probs_b):
    a = np.asarray(pids_a)
    b = np.asarray(pids_b)
    pa = np.asarray(probs_a, dtype=float)
    pb = np.asarray(probs_b, dtype=float)
    if a.size != b.size:
        raise ValueError('patient sets differ in size: primary=%d vs %d'
                         % (a.size, b.size))
    order_a = np.argsort(a, kind='mergesort')
    order_b = np.argsort(b, kind='mergesort')
    if not np.array_equal(a[order_a], b[order_b]):
        raise ValueError('patient sets differ between the two runs '
                         '(paired test would be invalid)')
    return pa[order_a], pb[order_b]



def build_h1(primary_model, primary_modality, siblings, seed,
             predictions_dir, n_boot, boot_seed, include_val=True):
    (prim_val_pids, prim_val_y, prim_val_p), \
        (prim_te_pids, prim_te_y, prim_te_p), _, _, _ = evaluate._load_pair(
            primary_model, primary_modality, seed, predictions_dir)

    pairs = []
    errors = []
    for sibling_model, sibling_mod, _ in siblings:
        try:
            (sv_pids, sv_y, sv_p), (st_pids, st_y, st_p), _, _, _ = \
                evaluate._load_pair(sibling_model, sibling_mod, seed,
                                    predictions_dir)
        except FileNotFoundError as exc:
            errors.append({'pair': '%s:%s' % (sibling_model, sibling_mod),
                           'dataset': 'any', 'error': str(exc)})
            continue

        for dataset, pids_p, y_p, p_p, pids_s, y_s, p_s in (
                ('test', prim_te_pids, prim_te_y, prim_te_p,
                 st_pids, st_y, st_p),
                ('val', prim_val_pids, prim_val_y, prim_val_p,
                 sv_pids, sv_y, sv_p)):
            if dataset == 'val' and not include_val:
                continue
            try:
                pP, pS = align_pair(pids_p, p_p, pids_s, p_s)
                y = np.asarray(y_p, dtype=int)[
                    np.argsort(np.asarray(pids_p), kind='mergesort')]
                y_s = np.asarray(y_s, dtype=int)[
                    np.argsort(np.asarray(pids_s), kind='mergesort')]
                if not np.array_equal(y, y_s):
                    raise ValueError('labels differ between the two runs')
            except ValueError as exc:
                errors.append({'pair': '%s:%s' % (sibling_model, sibling_mod),
                               'dataset': dataset, 'error': str(exc)})
                continue
            dl = delong_test(y, pP, pS)
            ci = bootstrap_auc_diff_ci(y, pP, pS, n_boot=n_boot,
                                       seed=boot_seed)
            pairs.append({
                'dataset': dataset,
                'sibling': '%s:%s' % (sibling_model, sibling_mod),
                'n': int(len(y)),
                'n_good': int((y == 0).sum()),
                'n_poor': int((y == 1).sum()),
                'auc_primary': dl['auc1'],
                'auc_sibling': dl['auc2'],
                'delta_auc': dl['diff'],
                'delong_se': dl['se_diff'],
                'delong_z': dl['z'],
                'delong_p': dl['p_two_sided'],
                'bootstrap_diff_ci95':
                    None if ci is None else [ci['lo'], ci['hi']],
            })
    return {'pairs': pairs, 'errors': errors}


def _is_comparator(run, primary_model, primary_modality, seed):
    model, modality, run_seed = run
    return (model, modality, run_seed) != (primary_model, primary_modality,
                                           seed)


def build_stats_report(primary_model, primary_modality, seed=SEED,
                       predictions_dir=PREDICTIONS_DIR,
                       reports_dir=REPORTS_DIR, n_boot=N_BOOT,
                       boot_seed=SEED, include_val=True, val_thresh='raw'):
    (val_pids, val_y, val_p), (test_pids, test_y, test_p), _, _, val_folds = \
        evaluate._load_pair(primary_model, primary_modality, seed,
                            predictions_dir)
    siblings = [r for r in evaluate.available_runs(predictions_dir)
                if _is_comparator(r, primary_model, primary_modality, seed)]

    h1 = build_h1(primary_model, primary_modality, siblings, seed,
                  predictions_dir, n_boot, boot_seed,
                  include_val=include_val)
    delong_ps = [pr['delong_p'] for pr in h1['pairs']
                 if pr['delong_p'] is not None]
    adjusted = holm_pvalues(delong_ps)
    adj_iter = iter(adjusted)
    for pr in h1['pairs']:
        pr['delong_p_holm'] = next(adj_iter) if pr['delong_p'] is not None \
            else None

    auc_point = compute_metrics(test_y, test_p)['auc']
    auc_ci = bootstrap_auc_ci(test_y, test_p, n_boot=n_boot, seed=boot_seed)
    ops = evaluate.detection_thresholds(val_p, val_y, mode=val_thresh,
                                        fold_ids=val_folds)
    clinical = {}
    for name, op in ops.items():
        entry = {'name': name, 'target_fpr': op['target_fpr'],
                 'threshold': op['threshold'], 'val': op['val'],
                 'test': None, 'test_fpr_ci95': None,
                 'test_recall_ci95': None}
        if op['threshold'] is not None:
            t = op['threshold']
            entry['test'] = evaluate.operating_metrics(test_y, test_p, t)
            entry['test_fpr_ci95'] = evaluate.boot_ci(
                test_y, test_p, t, rate='fpr', n_boot=n_boot, seed=boot_seed)
            entry['test_recall_ci95'] = evaluate.boot_ci(
                test_y, test_p, t, rate='recall', n_boot=n_boot,
                seed=boot_seed)
        clinical[name] = entry

    fpr_ci = clinical['op_3']['test_fpr_ci95']
    op3_test = clinical['op_3']['test']
    checks = {
        'rajajee_fpr_le_3_on_test': bool(
            op3_test is not None and op3_test['fpr'] <= 0.03),
        'rajajee_fpr_ci_upper_le_10': bool(
            fpr_ci is not None and fpr_ci[1] <= 0.10),
        'recall_ge_50_at_op3': bool(
            op3_test is not None and op3_test['recall'] >= 0.5),
        'auc_gt_0_80_on_test': bool(auc_point is not None and auc_point > 0.80),
    }
    checks['rajajee_reliable_h2'] = bool(
        checks['rajajee_fpr_le_3_on_test']
        and checks['rajajee_fpr_ci_upper_le_10']
        and checks['auc_gt_0_80_on_test'])

    report = {
        'tool': 'stats',
        'primary': {'model': primary_model, 'modality': primary_modality,
                    'seed': int(seed)},
        'n_boot': int(n_boot),
        'boot_seed': int(boot_seed),
        'val_thresh': val_thresh,
        'hypothesis1': {
            'datasets': (['test', 'val'] if include_val else ['test']),
            'pairs': h1['pairs'],
            'errors': h1['errors'],
            'holm_n_tests': int(len(delong_ps)),
        },
        'hypothesis2': {
            'n_test': int(len(test_y)),
            'n_test_good': int((test_y == 0).sum()),
            'n_test_poor': int((test_y == 1).sum()),
            'test_auc': auc_point,
            'test_auc_ci95': None if auc_ci is None else [auc_ci['lo'],
                                                          auc_ci['hi']],
            'clinical': clinical,
            'criterion_checks': checks,
        },
    }
    out = reports_dir / ('stats_%s_%s_s%d.json' % (primary_model,
                                                   primary_modality, seed))
    out.parent.mkdir(parents=True, exist_ok=True)
    save_json(out, report)
    log.info('statistical report written: %s', out)
    return report



def _parse_args(argv):
    ap = argparse.ArgumentParser(
        description='Statistical hypothesis tests (Step 8)')
    ap.add_argument('--primary', default='gat',
                    help='primary model tag (gat | rf | resnet | ...)')
    ap.add_argument('--modality', default='eeg_ecg')
    ap.add_argument('--seed', type=int, default=SEED)
    ap.add_argument('--n-boot', type=int, default=N_BOOT)
    ap.add_argument('--no-val', action='store_true',
                    help='only run DeLong on the held-out test set')
    ap.add_argument('--val-thresh', default='raw', choices=('raw', 'consensus'),
                    help='tier-4 H2 thresholds: raw pooled val (default) or '
                         'consensus = median of per-fold thresholds '
                         '(needs fold tags in the val npz)')
    ap.add_argument('--list', action='store_true',
                    help='list stored runs with val+holdout npz and exit')
    return ap.parse_args(argv)


def main(argv=None):
    args = _parse_args(argv)
    logging.basicConfig(level=logging.INFO, format='%(message)s')

    if args.list:
        for model, modality, seed in evaluate.available_runs():
            print('%-6s %-7s s%d' % (model, modality, seed))
        return 0

    report = build_stats_report(args.primary, args.modality, seed=args.seed,
                                n_boot=args.n_boot,
                                include_val=not args.no_val,
                                val_thresh=args.val_thresh)

    print('primary: %s:%s (seed %d)' % (args.primary, args.modality,
                                        args.seed))
    if report['hypothesis1']['errors']:
        print('skipped pairs (patient misalignment / missing artefacts):')
        for e in report['hypothesis1']['errors']:
            print('  - %s [%s]: %s' % (e['pair'], e['dataset'], e['error']))
    print('H1 — DeLong correlated AUC (AUC primary -> sibling, delta, '
          'se, p, Holm p, bootstrap 95%% CI of delta):')
    for pr in report['hypothesis1']['pairs']:
        print('  %-4s %s -> AUC %.4f vs %.4f  dAUC %+.4f  '
              'DeLong p=%.4g (Holm %.4g)  CI [%.4f, %.4f]'
              % (pr['dataset'], pr['sibling'],
                 pr['auc_primary'], pr['auc_sibling'], pr['delta_auc'],
                 pr['delong_p'], pr['delong_p_holm'],
                 pr['bootstrap_diff_ci95'][0], pr['bootstrap_diff_ci95'][1]))

    h2 = report['hypothesis2']
    ch = h2['criterion_checks']
    op3 = h2['clinical']['op_3']
    print('H2 — Rajajee Reliable on test (n=%d): AUC %.4f [%.4f, %.4f]'
          % (h2['n_test'], h2['test_auc'], h2['test_auc_ci95'][0],
             h2['test_auc_ci95'][1]))
    print('  op_3 (FPR<=3%% from val): FPR %.3f [%s, %s] | '
          'recall %.3f [%s, %s]'
          % (op3['test']['fpr'],
             (op3['test_fpr_ci95'][0] if op3['test_fpr_ci95'] else None),
             (op3['test_fpr_ci95'][1] if op3['test_fpr_ci95'] else None),
             op3['test']['recall'],
             (op3['test_recall_ci95'][0] if op3['test_recall_ci95'] else None),
             (op3['test_recall_ci95'][1] if op3['test_recall_ci95'] else None)))
    print('  checks: FPR<=3%%: %s | CI-upper<=10%%: %s | AUC>0.80: %s '
          '| H2 reliable: %s'
          % (ch['rajajee_fpr_le_3_on_test'],
             ch['rajajee_fpr_ci_upper_le_10'],
             ch['auc_gt_0_80_on_test'], ch['rajajee_reliable_h2']))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())