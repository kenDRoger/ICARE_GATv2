import json
import sys

import numpy as np

from explainable import loader as L
from paths import REPORTS_DIR


def edge_values(edge_index, A):
    A = np.asarray(A, dtype=float)
    return A[edge_index[0], edge_index[1]]


def patient_edge_attention(model, nfm, pids, edge_index, edge_weight,
                           device='cpu'):
    import interpret
    att = np.empty((len(pids), edge_index.shape[1]), dtype=float)
    for i, pid in enumerate(pids):
        A, _ = interpret.patient_attention(model, nfm, pid, edge_index,
                                           edge_weight, device)
        att[i] = edge_values(edge_index, A)
    return att


def edge_records(table, pids, att):
    att = np.asarray(att, dtype=float)
    if att.shape != (len(pids), len(table)):
        raise ValueError('attention %s does not match %d patients x %d edges'
                         % (att.shape, len(pids), len(table)))
    return [dict(index=row['index'], src=row['src'], dst=row['dst'],
                 src_name=row['src_name'], dst_name=row['dst_name'],
                 weight=row['weight'], self_loop=row['self_loop'],
                 mean_attention=float(att[:, i].mean()),
                 attention={p: float(att[k, i]) for k, p in enumerate(pids)})
            for i, row in enumerate(table)]


def spearman_rows(att, ref, columns):
    from scipy.stats import spearmanr
    out = []
    for a, r in zip(np.asarray(att, dtype=float), np.asarray(ref, dtype=float)):
        rho = spearmanr(a[columns], r[columns]).statistic
        out.append(float(rho) if np.isfinite(rho) else None)
    return out


def main():
    from scipy.stats import spearmanr
    from explainable import occlusion as O
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    b = L.load_all(device='cpu')
    model, nfm = b['model'], b['nfm']
    ei, ew = b['edge_index'], b['edge_weight']
    pids = [p for p in b['pids'] if p in set(nfm.patient_ids)]

    rep = REPORTS_DIR
    occ_path = rep / ('occlusion_gat_%s_s%d.json' % (L.MODALITY, L.SEED))
    occ = json.loads(occ_path.read_text())
    if pids != occ['patients']:
        raise ValueError('holdout patients differ from %s (%d vs %d)'
                         % (occ_path.name, len(pids), len(occ['patients'])))

    table = O.edge_table(ei, ew)
    if len(table) != len(occ['edges']):
        raise ValueError('edge count differs from %s (%d vs %d)'
                         % (occ_path.name, len(table), len(occ['edges'])))
    for row, ref in zip(table, occ['edges']):
        key = ('index', 'src', 'dst', 'self_loop', 'weight')
        if tuple(row[k] for k in key) != tuple(ref[k] for k in key):
            raise ValueError('edge %d misaligned with %s: %s vs %s'
                             % (row['index'], occ_path.name,
                                [row[k] for k in key], [ref[k] for k in key]))

    print('== edge attention: %d patients, %d edges (%d real, %d self-loops) =='
          % (len(pids), len(table),
             sum(1 for r in table if not r['self_loop']),
             sum(1 for r in table if r['self_loop'])))
    att = patient_edge_attention(model, nfm, pids, ei, ew, 'cpu')
    print('attention: shape %s, range %.4g .. %.4g'
          % (att.shape, att.min(), att.max()))

    abs_dP = np.abs(np.asarray([occ['edge_deltas'][p] for p in pids],
                               dtype=float))
    real = np.asarray([not r['self_loop'] for r in table])
    rhos = spearman_rows(att, abs_dP, real)
    finite = np.asarray([r for r in rhos if r is not None], dtype=float)
    summary = dict(mean=float(finite.mean()), median=float(np.median(finite)),
                   min=float(finite.min()), max=float(finite.max()),
                   n=int(finite.size))
    stored = occ.get('attention_vs_occlusion') or {}
    if stored and abs(summary['mean'] - stored['mean']) > 1e-6:
        print('WARNING: per-patient mean rho %.6f != stored %.6f'
              % (summary['mean'], stored['mean']))

    cohort = float(spearmanr(att[:, real].mean(axis=0),
                             abs_dP[:, real].mean(axis=0)).statistic)

    payload = {
        'tool': 'explainable.edge_attention',
        'model': 'gat', 'modality': L.MODALITY, 'seed': L.SEED,
        'attention_source': 'interpret.patient_attention, mean over the '
                            "patient's clips (same call as "
                            'patient_attention_*_s%d.json)' % L.SEED,
        'occlusion_source': occ_path.name,
        'n_patients': len(pids), 'patients': pids,
        'n_edges': len(table), 'n_real_edges': int(real.sum()),
        'edges': edge_records(table, pids, att),
        'per_patient_spearman': dict(zip(pids, rhos)),
        'spearman_summary': summary,
        'cohort_spearman': cohort,
    }
    out = rep / ('edge_attention_means_s%d.json' % L.SEED)
    out.write_text(json.dumps(payload, indent=2))

    print('per-patient Spearman (attention vs |dP|, real edges): mean %.4f '
          'median %.4f range %.4f..%.4f (n=%d)'
          % (summary['mean'], summary['median'], summary['min'],
             summary['max'], summary['n']))
    print('cohort Spearman (mean attention vs mean |dP|, %d real edges): %.4f'
          % (int(real.sum()), cohort))
    mean_att = att.mean(axis=0)
    order = [i for i in np.argsort(mean_att)[::-1]
             if not table[i]['self_loop']][:5]
    print('top-5 real edges by cohort mean attention:')
    for i in order:
        print('  %-6s->%-6s  attention %.5g  TE %.4f  mean |dP| %.4g'
              % (table[i]['src_name'], table[i]['dst_name'], mean_att[i],
                 table[i]['weight'], abs_dP[:, i].mean()))
    print('wrote %s' % out)
    return 0


if __name__ == '__main__':
    sys.exit(main())
