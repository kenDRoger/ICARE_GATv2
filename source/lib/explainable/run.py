import csv
import json
import sys

import numpy as np

from explainable import loader as L
from explainable import occlusion as O
from paths import REPORTS_DIR


def _top(rows, key, k=10, reverse=True):
    return sorted(rows, key=key, reverse=reverse)[:k]


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    do_nodes = '--no-nodes' not in argv
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    b = L.load_all(device='cpu')
    model, nfm = b['model'], b['nfm']
    ei, ew, pids = b['edge_index'], b['edge_weight'], b['pids']
    pids = [p for p in pids if p in set(nfm.patient_ids)]
    outcome = {p: int(nfm.labels[np.flatnonzero(nfm.patient_ids == p)[0]])
               for p in pids}

    table = O.edge_table(ei, ew)
    edges = [r['index'] for r in table]
    print('== occlusion study: %d patients, %d edges (%d real, %d self-loops) =='
          % (len(pids), len(edges),
             sum(1 for r in table if not r['self_loop']),
             sum(1 for r in table if r['self_loop'])))

    intact = O.intact_probabilities(model, nfm, pids, ei, ew, 'cpu')
    print('intact probabilities: mean %.4f  range %.4f-%.4f'
          % (np.mean(list(intact.values())), min(intact.values()),
             max(intact.values())))

    de = O.edge_deltas(model, nfm, pids, intact, ei, ew, 'cpu', edges)
    print('edge deltas done: max |dP| %.5f  median |dP| %.6f'
          % (np.abs(de).max(), np.median(np.abs(de))))

    dn = O.node_deltas(model, nfm, pids, intact, ei, ew, 'cpu') if do_nodes else None
    if dn is not None:
        print('node deltas done: max |dP| %.5f' % np.abs(dn).max())

    real = [j for j, r in enumerate(table) if not r['self_loop']]
    mean_abs = np.abs(de).mean(axis=0)
    mean_signed = de.mean(axis=0)
    for j, r in enumerate(table):
        r['mean_abs_dP'] = float(mean_abs[j])
        r['mean_signed_dP'] = float(mean_signed[j])
        r['n_patients_moved'] = int((np.abs(de[:, j]) > 1e-6).sum())
        y = np.array([outcome[p] for p in pids])
        r['mean_abs_dP_good'] = float(np.abs(de[y == 0, j]).mean())
        r['mean_abs_dP_poor'] = float(np.abs(de[y == 1, j]).mean())

    node_rows = []
    if dn is not None:
        y = np.array([outcome[p] for p in pids])
        for n in range(dn.shape[1]):
            node_rows.append(dict(
                node=n, name=O.eeg_names()[n] if n < 19 else 'ECG',
                mean_abs_dP=float(np.abs(dn[:, n]).mean()),
                mean_signed_dP=float(dn[:, n].mean()),
                mean_abs_dP_good=float(np.abs(dn[y == 0, n]).mean()),
                mean_abs_dP_poor=float(np.abs(dn[y == 1, n]).mean())))

    rho = None
    try:
        import interpret
        from scipy.stats import spearmanr
        src, dst = ei[0], ei[1]
        rhos = []
        for pid in pids:
            A, _ = interpret.patient_attention(model, nfm, pid, ei, ew, 'cpu')
            alpha = np.asarray([A[src[k], dst[k]] for k in edges])
            r = spearmanr(alpha[real], np.abs(de[pids.index(pid)][real])).statistic
            if np.isfinite(r):
                rhos.append(float(r))
        rho = dict(mean=float(np.mean(rhos)), median=float(np.median(rhos)),
                   min=float(np.min(rhos)), max=float(np.max(rhos)),
                   n_patients=len(rhos))
    except Exception as exc:                      # pragma: no cover
        print('attention comparison skipped: %s' % exc)

    width = 14
    print('\ntop edges by mean |dP| (real edges only):')
    for r in _top([t for t in table if not t['self_loop']],
                  lambda t: t['mean_abs_dP'], width):
        print('  %-3s%-3s %-6s->%-6s te=%.3f  |dP| %.5f  signed %+.5f  moved %2d/54'
              % (r['src'], r['dst'], r['src_name'], r['dst_name'], r['weight'],
                 r['mean_abs_dP'], r['mean_signed_dP'], r['n_patients_moved']))
    if node_rows:
        print('\ntop nodes by mean |dP|:')
        for r in _top(node_rows, lambda t: t['mean_abs_dP'], 8):
            print('  %-3s %-6s |dP| %.5f  signed %+.5f  good %.5f poor %.5f'
                  % (r['node'], r['name'], r['mean_abs_dP'],
                     r['mean_signed_dP'], r['mean_abs_dP_good'],
                     r['mean_abs_dP_poor']))
    if rho:
        print('\nattention vs |dP| rank agreement (per patient, 100 real edges): '
              'mean rho %+.3f (median %+.3f, range %+.3f..%+.3f, n=%d)'
              % (rho['mean'], rho['median'], rho['min'], rho['max'],
                 rho['n_patients']))

    rep = REPORTS_DIR
    out = rep / ('occlusion_gat_%s_s%d.json' % (L.MODALITY, L.SEED))
    out.write_text(json.dumps({
        'tool': 'explainable.run',
        'modality': L.MODALITY, 'seed': L.SEED,
        'masking': 'delete from edge_index and edge_weight (destination '
                   'attention renormalises)',
        'readout': 'mean of clip probabilities, model.eval(), no_grad',
        'n_patients': len(pids), 'patients': pids,
        'intact': intact,
        'delta_definition': 'P_intact - P_masked (positive = edge supported '
                            'the predicted class)',
        'edge_deltas': dict(zip(pids, de.tolist())),
        'edges': table,
        'node_deltas': None if dn is None else dict(zip(pids, dn.tolist())),
        'nodes': node_rows,
        'attention_vs_occlusion': rho,
        'top_edges': _top([t for t in table if not t['self_loop']],
                          lambda t: t['mean_abs_dP'], width),
    }, indent=2))

    csv_path = rep / ('occlusion_edges_gat_%s_s%d.csv' % (L.MODALITY, L.SEED))
    with open(csv_path, 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(table[0]))
        w.writeheader()
        w.writerows(table)

    print('\nwrote %s' % out)
    print('wrote %s' % csv_path)
    return 0


if __name__ == '__main__':
    sys.exit(main())
