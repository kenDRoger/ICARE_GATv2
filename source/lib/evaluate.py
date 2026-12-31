import argparse
import json
import logging

import numpy as np
import pandas as pd

from features.node_features import MODALITIES
from paths import PREDICTIONS_DIR, REPORTS_DIR
from utils import compute_metrics, save_json, set_seed

log = logging.getLogger('icare_model.evaluate')

SEED = 42



def threshold_at_fpr(probs, labels, target_fpr):
    y = np.asarray(labels, dtype=int)
    p = np.asarray(probs, dtype=float)
    if p.size == 0 or np.unique(y).size < 2:
        return None
    target_fpr = float(target_fpr)
    n_pos, n_neg = int((y == 1).sum()), int((y == 0).sum())
    best = None
    for t in np.unique(p)[::-1]:
        pred = (p > t).astype(int)
        fpr = float(((pred == 1) & (y == 0)).sum()) / max(n_neg, 1)
        if fpr <= target_fpr + 1e-12:
            recall = float(((pred == 1) & (y == 1)).sum()) / max(n_pos, 1)
            if best is None or recall > best[0] + 1e-12:
                best = (recall, float(t))
    if best is None:
        return float(p.max())
    return best[1]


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
        'threshold': float(threshold),
        'n': int(n),
        'n_negative': int((y == 0).sum()),
        'n_positive': int((y == 1).sum()),
        'tp': tp, 'fp': fp, 'fn': fn, 'tn': tn,
        'fpr': float(fp / max(fp + tn, 1)),
        'specificity': float(tn / max(tn + fp, 1)),
        'recall': float(tp / max(tp + fn, 1)),
        'tpr': float(tp / max(tp + fn, 1)),
        'precision': float(tp / max(tp + fp, 1)),
        'accuracy': float((tp + tn) / max(n, 1)),
        'f1': float(2 * tp / max(2 * tp + fp + fn, 1)),
    }


def boot_ci(y_true, probs, threshold, rate='fpr', n_boot=1000, seed=42):
    y = np.asarray(y_true, dtype=int)
    p = np.asarray(probs, dtype=float)
    pred = (p > threshold).astype(int)
    pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
    if pos.size == 0 or neg.size == 0:
        return None
    rng = np.random.default_rng(seed)
    vals = np.empty(n_boot, dtype=float)
    for i in range(n_boot):
        idx = np.concatenate([rng.choice(pos, size=pos.size, replace=True),
                              rng.choice(neg, size=neg.size, replace=True)])
        yy, pp = y[idx], pred[idx]
        tp = int(((pp == 1) & (yy == 1)).sum())
        fp = int(((pp == 1) & (yy == 0)).sum())
        fn = int(((pp == 0) & (yy == 1)).sum())
        if rate == 'fpr':
            vals[i] = fp / max(fp + int(((pp == 0) & (yy == 0)).sum()), 1)
        elif rate in ('recall', 'tpr'):
            vals[i] = tp / max(tp + fn, 1)
        elif rate == 'precision':
            vals[i] = tp / max(tp + fp, 1)
        else:
            raise ValueError("rate must be 'fpr', 'recall'/'tpr' or 'precision'")
    return (float(np.nanpercentile(vals, 2.5)), float(np.nanpercentile(vals, 97.5)))



def detection_thresholds(val_probs, val_labels, mode='raw', fold_ids=None):
    ops = {}
    for name, target in (('op_3', 0.03), ('op_5', 0.05), ('op_0', 0.0)):
        th = threshold_at_fpr(val_probs, val_labels, target)
        extra = {}
        if mode == 'consensus':
            if fold_ids is None:
                log.warning('consensus thresholds need the fold tags; '
                            'falling back to raw pooling')
            else:
                thr_folds = []
                for f in sorted(set(int(v) for v in fold_ids)):
                    pos = np.asarray(fold_ids) == f
                    t_f = threshold_at_fpr(val_probs[pos], val_labels[pos],
                                           target)
                    if t_f is not None:
                        thr_folds.append(float(t_f))
                if thr_folds:
                    th = float(np.median(thr_folds))
                    extra['fold_thresholds'] = thr_folds
        ops[name] = {
            'name': name,
            'target_fpr': float(target),
            'threshold': None if th is None else float(th),
            'val': None if th is None
                   else operating_metrics(val_labels, val_probs, th),
            **extra,
        }
    return ops



def _load_pair(model, modality, seed, predictions_dir):
    val_path = predictions_dir / ('val_%s_%s_s%d.npz' % (model, modality, seed))
    test_path = predictions_dir / (
        'holdout_%s_%s_s%d.npz' % (model, modality, seed))
    if not val_path.exists():
        raise FileNotFoundError(
            'missing validation predictions (CV pool): %s — re-run '
            'run_experiments.py (Step 7 requires val_*.npz)' % val_path)
    if not test_path.exists():
        raise FileNotFoundError(
            'missing holdout predictions: %s' % test_path)
    with np.load(val_path, allow_pickle=False) as dv, \
            np.load(test_path, allow_pickle=False) as dt:
        val_y = dv['outcome'].astype(int)
        val_p = dv['prob'].astype(float)
        val_pids = dv['patient_id'].astype(str)
        val_folds = (dv['fold'].astype(int).copy()
                     if 'fold' in dv.files else None)
        test_y = dt['outcome'].astype(int)
        test_p = dt['prob'].astype(float)
        test_pids = dt['patient_id'].astype(str)
    return (val_pids, val_y, val_p), (test_pids, test_y, test_p), \
        val_path.name, test_path.name, val_folds


def build_eval_report(model, modality, seed, predictions_dir=PREDICTIONS_DIR,
                      reports_dir=REPORTS_DIR, n_boot=1000, boot_seed=SEED,
                      val_thresh='raw'):
    (val_pids, val_y, val_p), (test_pids, test_y, test_p), \
        val_name, test_name, val_folds = _load_pair(
            model, modality, seed, predictions_dir)

    patient_metrics = compute_metrics(test_y, test_p)
    val_metrics = compute_metrics(val_y, val_p)

    ops = detection_thresholds(val_p, val_y, mode=val_thresh,
                               fold_ids=val_folds)
    clinical = {}
    for name, op in ops.items():
        entry = {'name': name, 'target_fpr': op['target_fpr'],
                 'threshold': op['threshold'], 'val': op['val'],
                 'test': None, 'test_fpr_ci95': None,
                 'test_recall_ci95': None}
        if 'fold_thresholds' in op:
            entry['fold_thresholds'] = op['fold_thresholds']
        if op['threshold'] is not None:
            t = op['threshold']
            entry['test'] = operating_metrics(test_y, test_p, t)
            entry['test_fpr_ci95'] = boot_ci(
                test_y, test_p, t, rate='fpr', n_boot=n_boot, seed=boot_seed)
            entry['test_recall_ci95'] = boot_ci(
                test_y, test_p, t, rate='recall', n_boot=n_boot,
                seed=boot_seed)
        clinical[name] = entry

    fpr_ci = clinical['op_3']['test_fpr_ci95']
    op3_test = clinical['op_3']['test']
    op5_test = clinical['op_5']['test']
    op0_test = clinical['op_0']['test']
    auc = patient_metrics.get('auc')

    checks = {
        'rajajee_fpr_le_3_on_test': bool(
            op3_test is not None and op3_test['fpr'] <= 0.03),
        'rajajee_fpr_ci_upper_le_10': bool(
            fpr_ci is not None and fpr_ci[1] <= 0.10),
        'recall_ge_50_at_op3': bool(
            op3_test is not None and op3_test['recall'] >= 0.5),
        'auc_gt_0_80_on_test': bool(auc is not None and auc > 0.80),
        'auc_gt_0_70_on_test': bool(auc is not None and auc > 0.70),
        'sandroni_fpr_zero_on_test': bool(
            op0_test is not None and op0_test['fpr'] <= 1e-12),
        'tpr_at_fpr_5': (op5_test['recall'] if op5_test is not None else None),
    }
    checks['rajajee_reliable_h2'] = bool(
        checks['rajajee_fpr_le_3_on_test']
        and checks['rajajee_fpr_ci_upper_le_10']
        and checks['auc_gt_0_80_on_test'])

    report = {
        'model': model, 'modality': modality, 'seed': seed,
        'n_boot': int(n_boot), 'boot_seed': int(boot_seed),
        'val_thresh': val_thresh,
        'input_files': {'val': val_name, 'test': test_name},
        'val_patients': int(len(val_y)),
        'val_good': int((val_y == 0).sum()),
        'val_poor': int((val_y == 1).sum()),
        'test_patients': int(len(test_y)),
        'test_good': int((test_y == 0).sum()),
        'test_poor': int((test_y == 1).sum()),
        'patient_metrics_test': patient_metrics,
        'patient_metrics_val': val_metrics,
        'clinical': clinical,
        'criterion_checks': checks,
    }
    out = reports_dir / ('eval_%s_%s_s%d.json' % (model, modality, seed))
    save_json(out, report)
    log.info('evaluation report written: %s', out)
    return report


def export_predictions(model, modality, seed,
                       predictions_dir=PREDICTIONS_DIR):
    (val_pids, val_y, val_p), (test_pids, test_y, test_p), _, _, _ = \
        _load_pair(model, modality, seed, predictions_dir)
    rows = []
    for pid, y, pr in zip(val_pids, val_y, val_p):
        rows.append({'split': 'val', 'patient_id': str(pid),
                     'outcome': int(y), 'probability': float(pr)})
    for pid, y, pr in zip(test_pids, test_y, test_p):
        rows.append({'split': 'test', 'patient_id': str(pid),
                     'outcome': int(y), 'probability': float(pr)})

    df = pd.DataFrame(rows, columns=['split', 'patient_id', 'outcome',
                                     'probability'])
    order = {'val': 0, 'test': 1}
    df['_split_order'] = df['split'].map(order)
    df = df.sort_values(['_split_order', 'patient_id']).drop(
        columns='_split_order').reset_index(drop=True)
    base = predictions_dir / ('patients_%s_%s_s%d' % (model, modality, seed))
    base.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(base.with_suffix('.csv'), index=False)
    with open(base.with_suffix('.json'), 'w', encoding='utf-8') as fh:
        json.dump(df.to_dict(orient='records'), fh, indent=2)
    log.info('per-patient predictions exported: %s.csv/.json (%d rows)',
             base.name, len(df))
    return df



def available_runs(predictions_dir=PREDICTIONS_DIR):
    runs = []
    for f in sorted(predictions_dir.glob('holdout_*.npz')):
        stem = f.stem[len('holdout_'):]
        try:
            rest, seed = stem.rsplit('_s', 1)
            model, _mod = rest.split('_', 1)
            modality = _mod
            for prefix in ('f8_pw_', 'f8_mlpctl_', 'f8_mil_', 'f8_'):
                if modality.startswith(prefix):
                    modality = modality[len(prefix):]
                    break
        except (ValueError, IndexError):
            continue
        if (predictions_dir / ('val_%s_%s_s%s.npz'
                               % (model, modality, seed))).exists():
            runs.append((model, modality, int(seed)))
    seen = set()
    out = []
    for r in runs:
        if r not in seen:
            seen.add(r)
            out.append(r)
    return out


def _parse_args(argv):
    ap = argparse.ArgumentParser(
        description='Clinical evaluation of stored holdout predictions (Step 7)')
    ap.add_argument('--model', default=None,
                    help='stored model tag (gat | rf | resnet | ...)')
    ap.add_argument('--modality', choices=MODALITIES, default=None)
    ap.add_argument('--seed', type=int, default=SEED)
    ap.add_argument('--n-boot', type=int, default=1000)
    ap.add_argument('--boot-seed', type=int, default=SEED)
    ap.add_argument('--list', action='store_true',
                    help='list stored runs with val+holdout npz and exit')
    ap.add_argument('--val-thresh', default='raw', choices=('raw', 'consensus'),
                    help='tier-4 thresholds: raw pooled val (default) or '
                         'consensus = median of per-fold thresholds '
                         '(needs fold tags in the val npz)')
    return ap.parse_args(argv)


def main(argv=None):
    args = _parse_args(argv)
    logging.basicConfig(level=logging.INFO, format='%(message)s')
    set_seed(args.seed)

    if args.list:
        for model, modality, seed in available_runs():
            print('%-6s %-7s s%d' % (model, modality, seed))
        return 0
    if not args.model or not args.modality:
        import sys
        print('provide --model and --modality, or use --list', file=sys.stderr)
        return 2

    report = build_eval_report(args.model, args.modality, args.seed,
                               n_boot=args.n_boot, boot_seed=args.boot_seed,
                               val_thresh=args.val_thresh)
    export_predictions(args.model, args.modality, args.seed)

    metrics = report['patient_metrics_test']
    op3 = report['clinical']['op_3']
    op5 = report['clinical']['op_5']
    op0 = report['clinical']['op_0']
    checks = report['criterion_checks']
    print('test AUC-ROC %.4f | AUPRC %.4f | F1 %.4f'
          % (metrics.get('auc'), metrics.get('auprc'), metrics.get('f1')))
    print('op_3 (FPR<=3%%): thr %.4f on val | FPR %.3f [%.3f, %.3f] | recall %.3f'
          % (op3['threshold'], op3['test']['fpr'],
             op3['test_fpr_ci95'][0], op3['test_fpr_ci95'][1],
             op3['test']['recall']))
    print('op_5 (FPR<=5%%): thr %.4f | recall(TPR) %.3f'
          % (op5['threshold'], op5['test']['recall']))
    print('op_0 (Sandroni FPR=0%%): thr %.4f | test FPR %.3f'
          % (op0['threshold'], op0['test']['fpr']))
    print('checks: FPR<=3%% @op3: %s | Rajajee CI upper <= 10%%: %s | '
          'recall>=50%% @op3: %s | '
          'AUC>0.80: %s | AUC>0.70: %s | Sandroni FPR=0: %s | TPR@FPR<=5%%: %s'
          % (checks['rajajee_fpr_le_3_on_test'],
             checks['rajajee_fpr_ci_upper_le_10'],
             checks['recall_ge_50_at_op3'], checks['auc_gt_0_80_on_test'],
             checks['auc_gt_0_70_on_test'],
             checks['sandroni_fpr_zero_on_test'], checks['tpr_at_fpr_5']))
    print('H2 (Rajajee Reliable: FPR<=3%% point + CI-upper<=10%% + AUC>0.80): %s'
          % checks['rajajee_reliable_h2'])
    return 0


if __name__ == '__main__':
    raise SystemExit(main())