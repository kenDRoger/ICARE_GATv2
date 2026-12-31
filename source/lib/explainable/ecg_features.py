import json

import numpy as np

from explainable import loader as L
from explainable import occlusion as O
from features.node_features import ECG_NODE_INDEX
from features.parquet_loader import HRV_FEATURE_COLUMNS
from paths import PLOTS_DIR, REPORTS_DIR, display_path

FEATURES = list(HRV_FEATURE_COLUMNS)
MOVED_EPS = 1e-6


def masked_features(x_all, feature=None, zero_node=False,
                    node=ECG_NODE_INDEX):
    x = np.asarray(x_all, dtype=np.float32).copy()
    if zero_node:
        x[:, node, :len(FEATURES)] = 0.0
    else:
        if not 0 <= int(feature) < len(FEATURES):
            raise ValueError('feature index %r not in 0..%d'
                             % (feature, len(FEATURES) - 1))
        x[:, node, int(feature)] = 0.0
    return x


def _stats(delta, y):
    return dict(
        mean_abs_dP=float(np.abs(delta).mean()),
        mean_signed_dP=float(delta.mean()),
        mean_abs_dP_good=float(np.abs(delta[y == 0]).mean()),
        mean_signed_dP_good=float(delta[y == 0].mean()),
        mean_abs_dP_poor=float(np.abs(delta[y == 1]).mean()),
        mean_signed_dP_poor=float(delta[y == 1].mean()),
        n_moved_gt_eps=int((np.abs(delta) > MOVED_EPS).sum()),
        n_moved_gt_eps_good=int((np.abs(delta[y == 0]) > MOVED_EPS).sum()),
        n_moved_gt_eps_poor=int((np.abs(delta[y == 1]) > MOVED_EPS).sum()),
    )


def _deltas(model, nfm, pids, intact, masked_x, ei, ew, device='cpu'):
    return np.asarray([intact[pid] - O.patient_prob(
        model, nfm, pid, ei, ew, device, cache=masked_x) for pid in pids])


def _plot(rows, out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6.0, 3.6))
    names = [r['feature'] for r in rows]
    vals = [r['mean_abs_dP'] for r in rows]
    signed = [r['mean_signed_dP'] for r in rows]
    bars = ax.bar(names, vals, color=['#c0504d' if s > 0 else '#4f81bd'
                                      for s in signed])
    for b, v, s in zip(bars, vals, signed):
        ax.text(b.get_x() + b.get_width() / 2, v, '%+.4f' % s,
                ha='center', va='bottom', fontsize=8)
    ax.set_ylabel('mean |dP|  (label = signed mean dP)')
    ax.set_title('ECG node 19 — per-HRV-feature occlusion (54 holdout patients)')
    ax.set_ylim(0, max(vals) * 1.25 if max(vals) > 0 else 1e-6)
    fig.tight_layout()
    fig.savefig(out, dpi=300, bbox_inches='tight')


def main():
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    b = L.load_all(device='cpu')
    model, nfm = b['model'], b['nfm']
    ei, ew = b['edge_index'], b['edge_weight']
    pids = [p for p in b['pids'] if p in set(nfm.patient_ids)]
    y = np.asarray([int(nfm.labels[np.flatnonzero(nfm.patient_ids == p)[0]])
                    for p in pids])
    x_all = nfm.node_features()
    print('== per-HRV-feature occlusion: %d patients (%d Good / %d Poor), '
          'feature order %s' % (len(pids), int((y == 0).sum()),
                                int((y == 1).sum()), FEATURES))

    intact = O.intact_probabilities(model, nfm, pids, ei, ew, 'cpu')
    print('intact P(Poor): mean %.4f' % np.mean(list(intact.values())))

    rows = []
    for j, name in enumerate(FEATURES):
        d = _deltas(model, nfm, pids, intact,
                    masked_features(x_all, feature=j), ei, ew)
        row = dict(feature=name, column=j, per_patient_delta={
            pid: float(di) for pid, di in zip(pids, d)})
        row.update(_stats(d, y))
        rows.append(row)
        print('  %-6s |dP| %.5f  signed %+.5f  moved %2d/%d'
              % (name, row['mean_abs_dP'], row['mean_signed_dP'],
                 row['n_moved_gt_eps'], len(pids)))

    dz = _deltas(model, nfm, pids, intact, masked_features(x_all, zero_node=True),
                 ei, ew)
    all_zero = dict(per_patient_delta={pid: float(di)
                                       for pid, di in zip(pids, dz)})
    all_zero.update(_stats(dz, y))
    print('  all-zero HRV |dP| %.5f  signed %+.5f  moved %2d/%d'
          % (all_zero['mean_abs_dP'], all_zero['mean_signed_dP'],
             all_zero['n_moved_gt_eps'], len(pids)))

    node_ref = None
    path = REPORTS_DIR / (
        'occlusion_gat_%s_s%d.json' % (L.MODALITY, L.SEED))
    if path.exists():
        rep = json.loads(path.read_text())
        for r in rep.get('nodes', []):
            if int(r['node']) == ECG_NODE_INDEX:
                node_ref = dict(source=display_path(path), **r)
    print('  ECG node deletion |dP| %s'
          % ('%.5f' % node_ref['mean_abs_dP'] if node_ref else 'missing'))

    payload = dict(
        tool='explainable.ecg_features',
        modality=L.MODALITY, seed=L.SEED, n_patients=len(pids),
        feature_order=FEATURES,
        feature_order_source='features.parquet_loader.HRV_FEATURE_COLUMNS '
                             '(build_node_features ECG node 19, log1p)',
        masking='node 19 data column set to 0 in every clip; mask column and '
                'graph untouched',
        readout='mean of clip probabilities, model.eval(), no_grad '
                '(explainable.occlusion._batched_probs)',
        delta_definition='P_intact - P_masked (positive = feature value '
                         'supported the predicted class)',
        moved_epsilon=MOVED_EPS,
        outcome_split='Good = label 0 (CPC 1-2), Poor = label 1 (CPC 3-5)',
        intact={pid: float(intact[pid]) for pid in pids},
        patients={pid: int(yi) for pid, yi in zip(pids, y)},
        features=rows,
        all_zero_hrv=all_zero,
        ecg_node_deletion=node_ref,
    )
    out = REPORTS_DIR / ('ecg_feature_occlusion_s%d.json' % L.SEED)
    out.write_text(json.dumps(payload, indent=2))
    png = PLOTS_DIR / ('ecg_feature_occlusion_s%d.png' % L.SEED)
    _plot(rows, png)
    print('wrote %s and %s' % (display_path(out), display_path(png)))


if __name__ == '__main__':
    main()
