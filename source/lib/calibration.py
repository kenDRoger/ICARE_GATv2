import logging

import numpy as np

log = logging.getLogger('icare_model.calibration')

SEED = 42



def _empirical_auc(pos, neg):
    n_pos, n_neg = pos.size, neg.size
    if n_pos == 0 or n_neg == 0:
        return None
    all_s = np.concatenate([pos, neg])
    ranks = np.argsort(np.argsort(all_s))
    order = np.argsort(all_s, kind='mergesort')
    sorted_s = all_s[order]
    mid_ranks = np.empty_like(all_s, dtype=float)
    i = 0
    while i < sorted_s.size:
        j = i
        while j + 1 < sorted_s.size and sorted_s[j + 1] == sorted_s[i]:
            j += 1
        mid_ranks[order[i:j + 1]] = 0.5 * (i + j) + 1.0
        i = j + 1
    r_pos = mid_ranks[:n_pos].sum()
    return float((r_pos - n_pos * (n_pos + 1) / 2.0)
                 / (n_pos * n_neg))


def operating_metrics(y_true, probs, threshold):
    y = np.asarray(y_true, dtype=int)
    p = np.asarray(probs, dtype=float)
    pred = (p > threshold).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())
    n = tp + fp + fn + tn
    return {
        'threshold': float(threshold), 'n': int(n),
        'n_negative': int((y == 0).sum()), 'n_positive': int((y == 1).sum()),
        'tp': tp, 'fp': fp, 'fn': fn, 'tn': tn,
        'fpr': float(fp / max(fp + tn, 1)),
        'specificity': float(tn / max(tn + fp, 1)),
        'recall': float(tp / max(tp + fn, 1)),
        'tpr': float(tp / max(tp + fn, 1)),
        'precision': float(tp / max(tp + fp, 1)),
        'accuracy': float((tp + tn) / max(n, 1)),
        'f1': float(2 * tp / max(2 * tp + fp + fn, 1)),
    }


def _patient_level_mean(pids, probs, labels=None):
    pids = np.asarray(pids, dtype='<U4')
    probs = np.asarray(probs, dtype=float)
    out_p, out_y, seen = [], [], []
    groups = {}
    for i, pid in enumerate(pids):
        groups.setdefault(str(pid), []).append(probs[i])
    if labels is not None:
        labels = np.asarray(labels, dtype=int)
        lab_map = {}
        for i, pid in enumerate(pids):
            lab_map.setdefault(str(pid), int(labels[i]))
    for pid in sorted(groups):
        out_p.append(float(np.mean(groups[pid])))
        seen.append(pid)
        out_y.append(lab_map[pid] if labels is not None else None)
    if labels is None:
        return np.asarray(seen), np.asarray(out_p), None
    return np.asarray(seen), np.asarray(out_p), np.asarray(out_y, dtype=int)



def fit_platt(labels, scores, max_iter=500, tol=1e-9):
    y = np.asarray(labels, dtype=float)
    z = np.asarray(scores, dtype=float)

    def logit(x, eps=1e-6):
        x = np.clip(x, eps, 1 - eps)
        return np.log(x / (1 - x))

    x = logit(z)
    X = np.column_stack([x, np.ones_like(x)])
    w = np.zeros(2)
    p = 0.5 * np.ones_like(y)
    for _ in range(max_iter):
        p = 1.0 / (1.0 + np.exp(-(X @ w)))
        W = np.maximum(p * (1 - p), 1e-12)
        g = X.T @ (y - p) - 1e-6 * w
        H = (X.T * W) @ X + 1e-6 * np.eye(2)
        step = np.linalg.solve(H, g)
        w = w + step
        if np.max(np.abs(step)) < tol:
            break
    a, b = float(w[0]), float(w[1])

    def f(score):
        return 1.0 / (1.0 + np.exp(-(a * logit(np.asarray(score, float)) + b)))
    f.__name__ = 'platt'
    return f


def fit_isotonic(labels, scores):
    y = np.asarray(labels, dtype=float)
    s = np.asarray(scores, dtype=float)
    order = np.argsort(s, kind='mergesort')
    s_s, y_s = s[order], y[order]
    blocks = [[v, v, 1] for v in y_s]
    i = 0
    while i < len(blocks) - 1:
        if blocks[i][1] > blocks[i + 1][1] + 1e-12:
            ssum, _, cnt = blocks[i]
            s2sum, _, c2 = blocks[i + 1]
            blocks[i] = [ssum + s2sum, (ssum + s2sum) / (cnt + c2), cnt + c2]
            del blocks[i + 1]
            if i > 0:
                i -= 1
        else:
            i += 1
    fitted = np.empty_like(s_s)
    idx = 0
    for bsum, bval, bcnt in blocks:
        fitted[idx:idx + bcnt] = bval
        idx += bcnt

    breaks = np.unique(s_s)
    vals = np.empty_like(breaks, dtype=float)
    for k, b in enumerate(breaks):
        sel = s_s == b
        vals[k] = np.mean(fitted[sel])

    def f(score):
        return np.interp(np.asarray(score, float), breaks, vals,
                         left=vals[0], right=vals[-1])
    f.__name__ = 'isotonic'
    return f


def fit_rank(labels, scores):
    y = np.asarray(labels, dtype=float)
    s = np.asarray(scores, dtype=float)
    order = np.argsort(s, kind='mergesort')
    ranks_sorted = np.empty(order.size)
    ranks_sorted[order] = (np.arange(1, order.size + 1)
                           / (order.size + 1.0))
    breaks = np.sort(np.unique(s))
    vals = np.empty(breaks.size, dtype=float)
    for k, b in enumerate(breaks):
        sel = s == b
        vals[k] = ranks_sorted[sel].mean()

    def f(score):
        sc = np.asarray(score, float)
        edges = np.concatenate([[-np.inf], breaks[1:-1], [np.inf]])
        q = np.searchsorted(breaks[:-1], sc, side='right')
        q = np.clip(q, 0, breaks.size - 1)
        r = vals[q]
        return r
    f.__name__ = 'rank'
    return f


CALIBRATORS = {'platt': fit_platt, 'isotonic': fit_isotonic, 'rank': fit_rank}



def build_calibration_report(model, modality, seed, method='rank',
                             predictions_dir=None):
    if predictions_dir is None:
        from paths import PREDICTIONS_DIR as predictions_dir
    from evaluate import threshold_at_fpr

    with np.load(predictions_dir / ('val_%s_%s_s%d.npz'
                                    % (model, modality, seed))) as dv:
        val_pids = dv['patient_id'].astype(str)
        val_y = dv['outcome'].astype(int)
        val_p = dv['prob'].astype(float)
    with np.load(predictions_dir / ('holdout_%s_%s_s%d.npz'
                                    % (model, modality, seed))) as dt:
        test_pids = dt['patient_id'].astype(str)
        test_y = dt['outcome'].astype(int)
        test_p = dt['prob'].astype(float)

    _, val_scores, val_lab = _patient_level_mean(val_pids, val_p, val_y)
    _, test_scores, test_lab = _patient_level_mean(test_pids, test_p, test_y)

    f = CALIBRATORS[method](val_lab, val_scores)
    val_c, test_c = f(val_scores), f(test_scores)

    auc_val_before = _empirical_auc(val_scores[val_lab == 1],
                                    val_scores[val_lab == 0])
    auc_val_after = _empirical_auc(val_c[val_lab == 1], val_c[val_lab == 0])
    auc_test_before = _empirical_auc(test_scores[test_lab == 1],
                                     test_scores[test_lab == 0])
    auc_test_after = _empirical_auc(test_c[test_lab == 1],
                                    test_c[test_lab == 0])

    ops = {}
    for name, target in (('op_3', 0.03), ('op_5', 0.05), ('op_0', 0.0)):
        th = threshold_at_fpr(val_c, val_lab, target)
        entry = {'name': name, 'target_fpr': float(target),
                 'threshold': None if th is None else float(th)}
        if th is not None:
            entry['val'] = operating_metrics(val_lab, val_c, th)
            entry['test'] = operating_metrics(test_lab, test_c, th)
        ops[name] = entry

    op3 = ops['op_3']
    checks = {
        'rajajee_fpr_le_3_on_test': bool(
            op3.get('test') and op3['test']['fpr'] <= 0.03),
        'recall_ge_50_at_op3': bool(
            op3.get('test') and op3['test']['recall'] >= 0.5),
        'sandroni_fpr_zero_on_test': bool(
            ops['op_0'].get('test')
            and ops['op_0']['test']['fpr'] <= 1e-12),
        'auc_gt_0_80_on_test': bool(auc_test_after is not None
                                    and auc_test_after > 0.80),
        'auc_gt_0_70_on_test': bool(auc_test_after is not None
                                    and auc_test_after > 0.70),
    }
    checks['rajajee_reliable_h2'] = bool(
        checks['rajajee_fpr_le_3_on_test']
        and checks['auc_gt_0_80_on_test'])

    report = {
        'model': model, 'modality': modality, 'seed': seed,
        'calibration_method': method,
        'fit_on': 'cv_pool_val_215_patients',
        'input': {'val': 'val_%s_%s_s%d.npz' % (model, modality, seed),
                  'test': 'holdout_%s_%s_s%d.npz'
                          % (model, modality, seed)},
        'auc': {'val_before': auc_val_before, 'val_after': auc_val_after,
                'test_before': auc_test_before, 'test_after': auc_test_after,
                'invariance_note': 'monotone transform — AUC unchanged up'
                                   ' to ties'},
        'clinical': ops,
        'criterion_checks': checks,
    }
    from paths import REPORTS_DIR
    out = REPORTS_DIR / ('eval_%s_%s_s%d__%scalib.json'
                         % (model, modality, seed, method))
    out.parent.mkdir(parents=True, exist_ok=True)
    import json
    with open(out, 'w', encoding='utf-8') as fh:
        json.dump(report, fh, indent=2)
    log.info('calibration report written: %s', out)
    return report, out


def _parse_args(argv):
    import argparse
    ap = argparse.ArgumentParser(
        description='Post-hoc probability calibration of stored predictions')
    ap.add_argument('--model', required=True,
                    help='stored model tag (gat | rf | resnet)')
    ap.add_argument('--modality', required=True, choices=('eeg', 'ecg',
                                                          'eeg_ecg'))
    ap.add_argument('--seed', type=int, default=SEED)
    ap.add_argument('--method', default='rank',
                    choices=tuple(sorted(CALIBRATORS)))
    return ap.parse_args(argv)


def main(argv=None):
    args = _parse_args(argv)
    logging.basicConfig(level=logging.INFO, format='%(message)s')
    report, out = build_calibration_report(args.model, args.modality,
                                           args.seed, args.method)
    print('== %s (%s calibration, fit on the 215-patient val pool)' %
          (out.name, args.method))
    print('AUC val %.3f -> %.3f (invariant) | test %.3f -> %.3f'
          % (report['auc']['val_before'], report['auc']['val_after'],
             report['auc']['test_before'], report['auc']['test_after']))
    for name in ('op_3', 'op_5', 'op_0'):
        op = report['clinical'][name]
        if op.get('test'):
            print('%s: thr %.4f | val FPR %.3f recall %.3f | '
                  'test FPR %.3f recall %.3f'
                  % (name, op['threshold'], op['val']['fpr'],
                     op['val']['recall'], op['test']['fpr'],
                     op['test']['recall']))
    print('checks:', report['criterion_checks'])
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
