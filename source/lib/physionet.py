import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from paths import METADATA_FILE, PREDICTIONS_DIR, RESULTS_DIR
from features.node_features import MODALITIES

SEED = 42
DEFAULT_THRESHOLD = 0.5
DEFAULT_HOSPITAL = 'I_CARE_COHORT'



def cpc_from_prob(p):
    p = np.clip(float(p), 0.0, 1.0)
    return 1.0 + 4.0 * p



def compute_challenge_score(y_true, y_prob, max_fpr=0.05):
    y = np.asarray(y_true, dtype=int).reshape(-1)
    p = np.asarray(y_prob, dtype=float).reshape(-1)
    if y.size != p.size:
        raise ValueError('y_true and y_prob must have the same length')
    info = {'max_fpr': float(max_fpr), 'threshold': None,
            'tp': 0, 'fp': 0, 'fn': 0, 'tn': 0}
    n_pos = int((y == 1).sum())
    n_neg = int((y == 0).sum())
    info['n_positive'] = n_pos
    info['n_negative'] = n_neg
    if n_pos == 0 or n_neg == 0:
        return float('nan'), info

    thresholds = np.unique(p)[::-1]
    fprs, tprs, counts = [], [], []
    for theta in thresholds:
        pred = p >= theta
        tp = int((pred & (y == 1)).sum())
        fp = int((pred & (y == 0)).sum())
        fn = n_pos - tp
        tn = n_neg - fp
        fprs.append(fp / (fp + tn) if (fp + tn) else float('nan'))
        tprs.append(tp / (tp + fn) if (tp + fn) else float('nan'))
        counts.append((theta, tp, fp, fn, tn))

    eligible = [i for i, f in enumerate(fprs)
                if np.isfinite(f) and f <= max_fpr]
    if not eligible:
        info['threshold'] = float(thresholds[0])
        return 0.0, info
    i = max(eligible)
    theta, tp, fp, fn, tn = counts[i]
    info.update({'threshold': float(theta), 'tp': tp, 'fp': fp,
                 'fn': fn, 'tn': tn,
                 'fpr': float(fp / (fp + tn)),
                 'tpr': float(tp / (tp + fn))})
    return float(tprs[i]), info


def binary_outcome_metrics(y_true, y_prob, threshold=DEFAULT_THRESHOLD):
    from sklearn.metrics import (average_precision_score, f1_score,
                                 roc_auc_score)

    y = np.asarray(y_true, dtype=int).reshape(-1)
    p = np.asarray(y_prob, dtype=float).reshape(-1)
    pred = (p > threshold).astype(int)
    out = {
        'auroc': (float(roc_auc_score(y, p))
                  if len(np.unique(y)) > 1 else float('nan')),
        'auprc': (float(average_precision_score(y, p))
                  if len(np.unique(y)) > 1 else float('nan')),
        'accuracy': float((pred == y).mean()),
        'f_measure': float(f1_score(y, pred, zero_division=0)),
    }
    return out


def write_scores_csv(path, challenge, metrics, threshold=DEFAULT_THRESHOLD):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        'Challenge Score: %.3f' % challenge['score'],
        'Outcome AUROC: %.3f' % metrics['auroc'],
        'Outcome AUPRC: %.3f' % metrics['auprc'],
        'Outcome Accuracy: %.3f' % metrics['accuracy'],
        'Outcome F-measure: %.3f' % metrics['f_measure'],
    ]
    with open(path, 'w', encoding='utf-8') as fh:
        fh.write('\n'.join(lines) + '\n')
    return path


def score_npz(npz_path, threshold=DEFAULT_THRESHOLD, max_fpr=0.05):
    data = np.load(npz_path)
    y = np.asarray(data['outcome']).astype(int).reshape(-1)
    p = np.asarray(data['prob'], dtype=float).reshape(-1)
    score, info = compute_challenge_score(y, p, max_fpr=max_fpr)
    metrics = binary_outcome_metrics(y, p, threshold=threshold)
    info['score'] = float(score)
    return {'challenge': info, 'metrics': metrics,
            'n_patients': int(y.size),
            'n_good': int((y == 0).sum()),
            'n_poor': int((y == 1).sum()),
            'threshold': float(threshold)}



def _write_challenge_file(root, pid, lines):
    patient_dir = Path(root) / str(pid)
    patient_dir.mkdir(parents=True, exist_ok=True)
    path = patient_dir / ('%s.txt' % pid)
    with open(path, 'w', encoding='utf-8') as fh:
        fh.write('\n'.join(lines) + '\n')
    return path


def _outcome_str(outcome):
    return 'Poor' if int(outcome) == 1 else 'Good'


def write_output(output_dir, pid, prob, threshold=DEFAULT_THRESHOLD):
    prob = float(prob)
    predicted = _outcome_str(1) if prob > threshold else _outcome_str(0)
    cpc = cpc_from_prob(prob)
    lines = [
        'Patient: %s' % pid,
        'Outcome: %s' % predicted,
        'Outcome Probability: %.4f' % prob,
        'CPC: %.2f' % cpc,
    ]
    return _write_challenge_file(output_dir, pid, lines)


def write_label(label_dir, pid, outcome, cpc_score, hospital=DEFAULT_HOSPITAL):
    lines = [
        'Patient: %s' % pid,
        'Hospital: %s' % hospital,
        'Outcome: %s' % _outcome_str(outcome),
        'CPC: %.3f' % float(cpc_score),
    ]
    return _write_challenge_file(label_dir, pid, lines)



def export_physionet(npz_path, labels_csv=METADATA_FILE,
                     out_root=RESULTS_DIR / 'physionet',
                     threshold=DEFAULT_THRESHOLD,
                     hospital=DEFAULT_HOSPITAL):
    data = np.load(npz_path)
    pids = np.asarray(data['patient_id']).astype(str)
    outcomes = np.asarray(data['outcome']).astype(int)
    probs = np.asarray(data['prob'], dtype=float)
    try:
        probs = probs.reshape(-1)
        pids = pids.reshape(-1)
        outcomes = outcomes.reshape(-1)
    except ValueError:
        pass

    metadata = pd.read_csv(labels_csv)
    metadata['_pid'] = metadata['patient_id'].astype(int).astype(
        str).str.zfill(4)
    cpc_by_pid = dict(zip(metadata['_pid'], metadata['cpc_score']))

    missing = sorted(set(pids) - set(cpc_by_pid))
    if missing:
        raise ValueError('metadata has no cpc_score for npz patients: %s'
                         % ', '.join(missing))

    labels_dir = Path(out_root) / 'labels'
    outputs_dir = Path(out_root) / 'outputs'
    for d in (labels_dir, outputs_dir):
        d.mkdir(parents=True, exist_ok=True)

    order = np.argsort(pids)
    for i in order:
        pid, y, p = pids[i], int(outcomes[i]), float(probs[i])
        write_output(outputs_dir, pid, p, threshold=threshold)
        write_label(labels_dir, pid, y, cpc_by_pid[pid], hospital=hospital)

    return {
        'n_patients': int(len(pids)),
        'n_good': int((outcomes == 0).sum()),
        'n_poor': int((outcomes == 1).sum()),
        'threshold': float(threshold),
        'hospital': hospital,
        'labels_dir': str(labels_dir),
        'outputs_dir': str(outputs_dir),
    }



def available_holdouts(predictions_dir=PREDICTIONS_DIR):
    runs = []
    for f in sorted(predictions_dir.glob('holdout_*.npz')):
        try:
            rest, seed = f.stem[len('holdout_'):].rsplit('_s', 1)
            model, modality = rest.split('_', 1)
            runs.append((model, modality, int(seed)))
        except ValueError:
            continue
    return runs


def _parse_args(argv):
    ap = argparse.ArgumentParser(
        description='Export stored predictions to the PhysioNet Challenge 2023 '
                    'submission format (methodology e.7.2)')
    ap.add_argument('--model', default=None,
                    help='artifact model tag: gat / rf / resnet, plus the '
                         'iteration-geometry tags (gat_f8[_...]) — any '
                         'stored holdout_<model>_<modality>_s<seed>.npz is '
                         'valid')
    ap.add_argument('--modality', choices=MODALITIES, default=None)
    ap.add_argument('--seed', type=int, default=SEED)
    ap.add_argument('--npz', default=None,
                    help='explicit holdout npz path (overrides --model/--modality)')
    ap.add_argument('--labels', default=METADATA_FILE,
                    help='metadata.csv with patient_id + cpc_score (labels)')
    ap.add_argument('--out', default=RESULTS_DIR / 'physionet',
                    help='output root; {labels,outputs} trees are created here')
    ap.add_argument('--threshold', type=float, default=DEFAULT_THRESHOLD,
                    help='predicted-label cut (strict >; default 0.5)')
    ap.add_argument('--hospital', default=DEFAULT_HOSPITAL,
                    help='single hospital identifier for labels (default: cohort id)')
    ap.add_argument('--scores-out', default=None,
                    help='write the Challenge-style scores.csv here (default: '
                         '<--out>/scores.csv); pass an empty string to disable')
    ap.add_argument('--no-export', action='store_true',
                    help='score the npz only; skip the labels/outputs trees')
    ap.add_argument('--list', action='store_true',
                    help='list stored holdout npz and exit')
    return ap.parse_args(argv)


def main(argv=None):
    args = _parse_args(argv)
    import logging
    logging.basicConfig(level=logging.INFO, format='%(message)s')

    if args.list:
        for model, modality, seed in available_holdouts():
            print('%-6s %-7s s%d' % (model, modality, seed))
        return 0

    if args.npz:
        npz_path = str(args.npz)
    elif args.model and args.modality:
        npz_path = PREDICTIONS_DIR / ('holdout_%s_%s_s%d.npz'
                                      % (args.model, args.modality, args.seed))
    else:
        print('provide --model + --modality (+ --seed), --npz, or --list',
              file=__import__('sys').stderr)
        return 2

    if not np.isfinite(args.threshold) or not (0.0 <= args.threshold <= 1.0):
        print('--threshold must be in [0, 1]', file=__import__('sys').stderr)
        return 2

    summary = None
    if not args.no_export:
        summary = export_physionet(npz_path, labels_csv=args.labels,
                                   out_root=args.out,
                                   threshold=args.threshold,
                                   hospital=args.hospital)
        print('PhysioNet 2023 export written: %d patients (%d Good / %d Poor)'
              % (summary['n_patients'], summary['n_good'],
                 summary['n_poor']))
        print('  labels  -> %s' % summary['labels_dir'])
        print('  outputs -> %s' % summary['outputs_dir'])
        print('  predicted label = Poor iff prob > %.2f | CPC = 1.0 + 4.0*prob | '
              'hospital = %s' % (summary['threshold'], summary['hospital']))

    scored = score_npz(npz_path, threshold=args.threshold)
    ch, me = scored['challenge'], scored['metrics']
    print('Challenge Score (TPR at FPR <= %.2f): %.3f  '
          '[threshold %.4f | TP %d FP %d FN %d TN %d | FPR %.3f]'
          % (ch['max_fpr'], ch['score'], ch['threshold'] or float('nan'),
             ch['tp'], ch['fp'], ch['fn'], ch['tn'], ch.get('fpr', float('nan'))))
    print('  Outcome AUROC %.3f | AUPRC %.3f | Accuracy %.3f | F-measure %.3f'
          % (me['auroc'], me['auprc'], me['accuracy'], me['f_measure']))
    scores_out = args.scores_out
    if scores_out is None:
        scores_out = str(Path(args.out) / 'scores.csv')
    if scores_out:
        path = write_scores_csv(scores_out, ch, me,
                                threshold=args.threshold)
        print('  scores  -> %s' % path)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())