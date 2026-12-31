"""Node- and edge-occlusion attribution of the EEG-only arm (inference only).

The EEG-only GAT was reported on the same 54-patient holdout as the multimodal
model but was never attributed: no node or edge ranking exists for it.  This
runs the same occlusion study the multimodal arm went through
(:mod:`explainable.occlusion`: delete one node or one edge from
``edge_index``/``edge_weight``, re-predict, record ``dP = P_intact -
P_masked``) on the saved EEG-only checkpoint, so the two rankings are produced
by one readout and can be compared.

Before anything is attributed the reloaded checkpoint must reproduce the
archived holdout probabilities it is supposed to have produced; a mismatch
above ``TOL`` stops the run without writing, because a comparison built on a
checkpoint that no longer reproduces its own predictions would be a
comparison with nothing.

Nothing is trained and nothing is fitted on the holdout: the run is forward
passes only.

    PYTHONPATH=source/lib .venv/bin/python source/lib/attribution_eeg_only.py

Writes results/reports/attribution_eeg_only_s42.json and reads
results/reports/occlusion_gat_eeg_ecg_s42.json (the multimodal arm, from
``python -m explainable.run``) for the ordering comparison.
"""
import argparse
import json
import sys

import numpy as np
from scipy.stats import spearmanr

import interpret
from explainable import loader as L
from explainable import occlusion as O
from paths import REPORTS_DIR

MODALITY = 'eeg'
FUSED_MODALITY = 'eeg_ecg'
TOL = 1e-3
TOP_K = 10


class ReproductionError(RuntimeError):
    pass


def reproduction_deviation(intact, archive):
    dev = {p: abs(float(intact[p]) - float(v)) for p, v in archive.items()
           if p in intact}
    if not dev:
        raise ReproductionError('no archived patient is in the scored set')
    pid = max(dev, key=dev.get)
    return dev[pid], pid


def ensure_reproduces(intact, archive, tol=TOL):
    dev, pid = reproduction_deviation(intact, archive)
    if dev > tol:
        raise ReproductionError(
            'patient %s deviates by %.6f (> %.0e): the checkpoint does not '
            'reproduce the archived predictions' % (pid, dev, tol))
    return dev, pid


def node_ranking(delta, names):
    delta = np.atleast_2d(np.asarray(delta, dtype=float))
    rows = [dict(node=n, name=names[n],
                 mean_abs_dP=float(np.abs(delta[:, n]).mean()),
                 mean_signed_dP=float(delta[:, n].mean()))
            for n in range(delta.shape[1])]
    return sorted(rows, key=lambda r: -r['mean_abs_dP'])


def edge_ranking(table, delta, k=TOP_K):
    delta = np.atleast_2d(np.asarray(delta, dtype=float))
    rows = []
    for j, row in enumerate(table):
        if row['self_loop']:
            continue
        rows.append(dict(index=row['index'],
                         edge='%s->%s' % (row['src_name'], row['dst_name']),
                         weight=row['weight'],
                         mean_abs_dP=float(np.abs(delta[:, j]).mean()),
                         mean_signed_dP=float(delta[:, j].mean()),
                         n_patients_moved=int((np.abs(delta[:, j]) > 1e-6).sum())))
    rows.sort(key=lambda r: (-r['mean_abs_dP'], r['index']))
    return rows[:k]


def ordering_comparison(rows, other_rows):
    mine = {r['name']: r['mean_abs_dP'] for r in rows}
    theirs = {r['name']: r['mean_abs_dP'] for r in other_rows}
    shared = [name for name in mine if name in theirs]
    order_mine = [r['name'] for r in rows if r['name'] in theirs]
    order_theirs = [r['name'] for r in sorted(
        (r for r in other_rows if r['name'] in mine),
        key=lambda r: -r['mean_abs_dP'])]
    rho = spearmanr([mine[n] for n in shared],
                    [theirs[n] for n in shared]).statistic
    return dict(shared_nodes=len(shared),
                same_order=order_mine == order_theirs,
                spearman_mean_abs_dP=float(rho) if np.isfinite(rho) else None,
                eeg_only_order=order_mine,
                other_order=order_theirs)


def _summarise_edges(rows_all):
    d = np.asarray([r['mean_abs_dP'] for r in rows_all], dtype=float)
    if not d.size:
        return None
    top = np.sort(d)[::-1]
    return dict(top_edge_share=float(top[0] / d.sum()),
                top10_share=float(top[:10].sum() / d.sum()),
                median_abs_dP=float(np.median(d)),
                n_above_1e3=int((d > 1e-3).sum()),
                n_above_1e2=int((d > 1e-2).sum()),
                n_real_edges=int(d.size))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--seed', type=int, default=L.SEED)
    ap.add_argument('--device', default='cpu')
    ap.add_argument('--k', type=int, default=TOP_K)
    args = ap.parse_args(argv)

    fused_path = REPORTS_DIR / ('occlusion_gat_%s_s%d.json'
                                % (FUSED_MODALITY, args.seed))
    if not fused_path.exists():
        print('missing the multimodal attribution: run '
              '`PYTHONPATH=source/lib python -m explainable.run` first (%s)'
              % fused_path)
        return 1

    b = L.load_all(MODALITY, args.seed, args.device)
    model, nfm = b['model'], b['nfm']
    ei, ew = b['edge_index'], b['edge_weight']
    pids = [p for p in b['pids'] if p in set(nfm.patient_ids)]

    intact = O.intact_probabilities(model, nfm, pids, ei, ew, args.device)
    try:
        dev, dev_pid = ensure_reproduces(intact, b['archive'])
    except ReproductionError as exc:
        print('reproduction guard failed: %s' % exc)
        print('nothing written')
        return 1
    print('guard passed: largest deviation %.3g (patient %s) over %d patients'
          % (dev, dev_pid, len(pids)))

    table = O.edge_table(ei, ew)
    dn = O.node_deltas(model, nfm, pids, intact, ei, ew, args.device)
    de = O.edge_deltas(model, nfm, pids, intact, ei, ew, args.device,
                       [r['index'] for r in table])
    names = interpret.channel_names(pids[0])[:int(ei.max()) + 1]

    node_rows = node_ranking(dn, names)
    edge_rows = edge_ranking(table, de, args.k)
    real = [j for j, r in enumerate(table) if not r['self_loop']]
    all_edges = edge_ranking(table, de, k=len(real))

    fused = json.loads(fused_path.read_text())
    comparison = ordering_comparison(node_rows, fused['nodes'])
    comparison['source'] = str(fused_path.relative_to(REPORTS_DIR.parent.parent))
    comparison['multimodal_node_ranking'] = [r['name'] for r in
                                             sorted(fused['nodes'],
                                                    key=lambda r: -r['mean_abs_dP'])]
    comparison['multimodal_top_edge'] = fused['top_edges'][0]['src_name'] + '->' + \
        fused['top_edges'][0]['dst_name']

    rec = dict(
        tool='attribution_eeg_only',
        model=b['meta']['model_file'],
        modality=MODALITY, seed=args.seed,
        n_patients=len(pids), n_nodes=int(ei.max()) + 1,
        n_edges=int(ei.shape[1]),
        readout='mean of clip probabilities, model.eval(), no_grad',
        delta_definition='P_intact - P_masked (positive = the deleted element '
                         'supported the prediction)',
        reproduction=dict(largest_abs_deviation=dev, patient=dev_pid,
                          tolerance=TOL, n_patients=len(pids)),
        intact_probability={p: round(float(intact[p]), 6) for p in pids},
        node_names=names,
        node_ranking=node_rows,
        strongest_edges=edge_rows,
        edge_effect=_summarise_edges(all_edges),
        comparison_with_multimodal=comparison,
    )
    out = REPORTS_DIR / ('attribution_eeg_only_s%d.json' % args.seed)
    out.write_text(json.dumps(rec, indent=2))

    print('\nnode ranking (mean |dP|):')
    for r in node_rows:
        print('  %-5s |dP| %.5f  signed %+.5f' % (r['name'], r['mean_abs_dP'],
                                                  r['mean_signed_dP']))
    print('\nstrongest edges:')
    for r in edge_rows:
        print('  %-10s |dP| %.5f  signed %+.5f  moved %d/%d'
              % (r['edge'], r['mean_abs_dP'], r['mean_signed_dP'],
                 r['n_patients_moved'], len(pids)))
    print('\nvs multimodal: same node order %s' % comparison['same_order'])
    print('  eeg-only %s' % ' > '.join(comparison['eeg_only_order'][:5]))
    print('  fused    %s' % ' > '.join(comparison['other_order'][:5]))
    print('\nwrote %s' % out)
    return 0


if __name__ == '__main__':
    sys.exit(main())
