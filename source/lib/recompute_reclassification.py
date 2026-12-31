"""Recover the per-patient ablated probabilities the interpret report discarded.

``interpret.py`` computes the ablated probabilities for every removal budget but
keeps only the AUC deltas, so ``reclassification.available`` is false and the
manuscript could not state how many classifications changed.  This re-runs the
same forward passes on the same checkpoint and graph and saves the probabilities.

Guards: refuses to write unless the unablated rerun reproduces the saved holdout
predictions to 1e-3, and unless the intact AUC and every per-budget top-k AUC
reproduce the stored report to 1e-9, so the recovered probabilities are provably
the ones behind the published fidelity numbers.
"""
import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from cv import load_patient_outcomes                                   # noqa: E402
from features.node_features import build_node_features                 # noqa: E402
from features.parquet_loader import load_features, load_validity       # noqa: E402
from interpret import (                                               # noqa: E402
    METADATA_FILE, REPORTS_DIR, PREDICTIONS_DIR, SEED,
    _patient_prob, _resolve_device, attention_heatmaps,
    holdout_graph, load_final_model, make_plan, normalise_edges,
    plan_patients, set_seed,
)

log = logging.getLogger('icare_model.recompute_reclassification')

K_GRID = (2, 4, 6, 8, 10, 15, 20)
EVAL_REPORT = REPORTS_DIR / 'eval_gat_eeg_ecg_s42.json'
EVAL = json.loads(EVAL_REPORT.read_text(encoding='utf-8'))
THRESHOLDS = (0.50, float(EVAL['clinical']['op_3']['threshold']))
K_REF = 8
TOL = 1e-9
PUBLISHED_TOL = 1e-3


def _auc(labels, probs):
    from sklearn.metrics import roc_auc_score
    return float(roc_auc_score(np.asarray(labels, int), np.asarray(probs, float)))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--report', default=str(REPORTS_DIR / 'interpret_gat_eeg_ecg_s42.json'))
    ap.add_argument('--published', default=str(PREDICTIONS_DIR / 'holdout_gat_eeg_ecg_s42.npz'),
                    help='saved holdout predictions the rerun must reproduce')
    ap.add_argument('--out-json', default=str(REPORTS_DIR / 'reclassification_s42.json'))
    ap.add_argument('--device', default='auto')
    ap.add_argument('--jobs', type=int, default=8)
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO)

    stored = json.load(open(args.report))
    fid = stored['fidelity']
    device = _resolve_device(None if args.device == 'auto' else torch.device(args.device))
    set_seed(SEED)

    md = load_patient_outcomes(METADATA_FILE)
    labels = dict(zip(md['patient_id'], md['outcome_label']))
    plan = make_plan(md, smoke=False, seed=SEED)
    pid_list = list(plan.test_patients)

    edge_index, edge_weight = holdout_graph(plan, 'eeg_ecg', jobs=args.jobs)
    weights = normalise_edges(edge_weight)
    df = load_features(strict=False)
    df = df[df['Patient_ID'].isin(plan_patients(plan))]
    nfm = build_node_features(df, 'eeg_ecg', validity=load_validity())
    model, meta = load_final_model('eeg_ecg', SEED)
    model.to(device)
    model.eval()

    maps = attention_heatmaps(model, nfm, pid_list, edge_index, edge_weight, device)
    y = np.asarray([int(labels[p]) for p in pid_list])
    intact = np.asarray([maps[p]['prob'] for p in pid_list])

    pub = np.load(args.published)
    pub_ids = [str(p) for p in pub['patient_id']]
    if set(pub_ids) != set(pid_list):
        raise SystemExit('patient set mismatch against %s' % args.published)
    order = [pub_ids.index(p) for p in pid_list]
    pub_prob = np.asarray(pub['prob'], dtype=float)[order]
    pub_y = np.asarray(pub['outcome'], dtype=int)[order]
    if not np.array_equal(pub_y, y):
        raise SystemExit('outcome label mismatch against %s' % args.published)
    dev = np.abs(intact - pub_prob)
    i_max = int(np.argmax(dev))
    reproduction = {
        'source': str(args.published),
        'n_patients': len(pid_list),
        'tolerance': PUBLISHED_TOL,
        'max_abs_deviation': float(dev[i_max]),
        'max_deviation_patient': pid_list[i_max],
        'mean_abs_deviation': float(dev.mean()),
        'passed': bool(dev.max() <= PUBLISHED_TOL),
        'probabilities': {'rerun': intact.tolist(), 'published': pub_prob.tolist()},
    }
    if not reproduction['passed']:
        raise SystemExit('published predictions not reproduced: patient %s deviates by %.6f'
                         % (pid_list[i_max], dev[i_max]))
    log.info('reproduced %s to %.2e', args.published, dev[i_max])

    auc_intact = _auc(y, intact)
    if abs(auc_intact - fid['auc_intact']) > TOL:
        raise SystemExit('intact AUC mismatch: %.12f vs stored %.12f'
                         % (auc_intact, fid['auc_intact']))

    E = int(edge_index.shape[1])
    waterfall = np.asarray(edge_index, dtype=np.int64)
    top_probs = {}
    for k in K_GRID:
        probs = np.empty(len(pid_list))
        for i, pid in enumerate(pid_list):
            scores = maps[pid]['A'][waterfall[0], waterfall[1]]
            keep = np.ones(E, dtype=bool)
            keep[np.argsort(scores)[::-1][:k]] = False
            probs[i] = _patient_prob(model, nfm, pid, waterfall[:, keep],
                                     weights[keep], device)
        top_probs[k] = probs
        want = next(b['auc_top'] for b in fid['per_budget'] if b['k'] == k)
        got = _auc(y, probs)
        log.info('k=%2d auc_top=%.12f (stored %.12f)', k, got, want)
        if abs(got - want) > TOL:
            raise SystemExit('k=%d top-k AUC mismatch: %.12f vs stored %.12f'
                             % (k, got, want))

    counts = {}
    for t in THRESHOLDS:
        base = (intact >= t).astype(int)
        per_k = {}
        for k, probs in top_probs.items():
            moved = (probs >= t).astype(int)
            flip = np.flatnonzero(moved != base)
            per_k[str(k)] = {
                'n_changed': int(len(flip)),
                'to_poor': int(((moved == 1) & (base == 0)).sum()),
                'to_good': int(((moved == 0) & (base == 1)).sum()),
                'patients': [str(pid_list[i]) for i in flip],
                'max_prob_shift': float(np.max(np.abs(probs - intact))),
                'median_prob_shift': float(np.median(np.abs(probs - intact))),
            }
        counts['%.4f' % t] = per_k

    ref = top_probs[K_REF]
    t_tags = {
        t: ('050' if abs(t - 0.50) < 1e-12 else f'{t:.4f}'.replace('.', ''))
        for t in THRESHOLDS
    }
    ref_rows = []
    for i, pid in enumerate(pid_list):
        row = {
            'patient_id': pid, 'outcome': int(y[i]),
            'prob_intact': float(intact[i]), 'prob_top': float(ref[i]),
        }
        for t in THRESHOLDS:
            tag = t_tags[t]
            row[f'class_intact_{tag}'] = int(intact[i] >= t)
            row[f'class_top_{tag}'] = int(ref[i] >= t)
            row[f'changed_{tag}'] = bool((intact[i] >= t) != (ref[i] >= t))
        ref_rows.append(row)

    out = {
        'tool': 'recompute_reclassification',
        'model': meta.get('model', 'gat'), 'modality': 'eeg_ecg', 'seed': SEED,
        'model_file': meta.get('model_file'),
        'n_patients': len(pid_list), 'n_edges': E,
        'k_grid': list(K_GRID),
        'thresholds': list(THRESHOLDS),
        'reproduction': reproduction,
        'auc_intact': auc_intact,
        'guards': {'auc_intact': True,
                   'per_budget_auc_top': {str(b['k']): b['auc_top'] for b in fid['per_budget']}},
        'reclassification': counts,
        'reference_budget': {
            'k': K_REF,
            'auc_intact': auc_intact, 'auc_top': _auc(y, ref),
            **{
                f'accuracy_intact_{t_tags[t]}': float(((intact >= t) == y).mean())
                for t in THRESHOLDS
            },
            **{
                f'accuracy_top_{t_tags[t]}': float(((ref >= t) == y).mean())
                for t in THRESHOLDS
            },
            'patients': ref_rows,
        },
    }
    Path(args.out_json).write_text(json.dumps(out, indent=2))
    for t in THRESHOLDS:
        line = ', '.join('%s:%d' % (k, counts['%.4f' % t][k]['n_changed'])
                         for k in counts['%.4f' % t])
        log.info('threshold %.4f changes by k -> %s', t, line)
    log.info('wrote %s', args.out_json)


if __name__ == '__main__':
    main()
