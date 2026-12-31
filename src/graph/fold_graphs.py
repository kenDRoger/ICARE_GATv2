import sys
from pathlib import Path

_SRC = Path(__file__).resolve().parent.parent
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

import argparse
import hashlib
import json
import logging

import numpy as np
import pandas as pd

from paths import CONNECTIVITY_DIR, ensure_dirs
from graph.transfer_entropy import (
    DEFAULT_TE_PARAMS,
    TransferEntropyStore,
    precompute_te,
    te_cache_tag,
    _write_cache_atomic,
)
from graph.adjacency import build_adjacency
from features.node_features import ECG_NODE_INDEX, MODALITIES

log = logging.getLogger('icare_model.fold_graphs')

DEFAULT_TOPOLOGY = {
    'mode': 'topk', 'k': 5, 'threshold': 0.0,
    'directed': True, 'weighted': True,
}



def plan_patients(plan):
    train_all = set().union(*(set(f.train.tolist()) for f in plan.folds))
    return sorted(train_all | set(plan.test_patients.tolist()))


def node_indices(modality):
    if modality == 'eeg':
        return np.arange(ECG_NODE_INDEX)
    if modality == 'ecg':
        return np.array([ECG_NODE_INDEX])
    return np.arange(ECG_NODE_INDEX + 1)



def precompute_plan_te(plan, te_params=None, jobs=8):
    te_params = dict(te_params or DEFAULT_TE_PARAMS)
    store = TransferEntropyStore(params=te_params)
    store.precompute(plan_patients(plan), jobs=jobs)
    return store


def _params_tag(params):
    return te_cache_tag(params)


def _pids_tag(patient_ids):
    joined = ','.join(sorted(patient_ids))
    return hashlib.md5(joined.encode()).hexdigest()[:8]


def _aggregated_path(kind, k, patient_ids, te_params):
    return CONNECTIVITY_DIR / 'te_agg_{}_{}_{}_{}.npz'.format(
        kind, k, _pids_tag(patient_ids), _params_tag(te_params))


def _load_aggregated(path):
    with np.load(path) as d:
        return d['te'].astype(np.float32)


def _save_aggregated(path, te_mean, te_params):
    ensure_dirs()
    _write_cache_atomic(path, {
        'te': te_mean,
        'params': np.array([json.dumps(te_params)]),
    })


def _fold_by_number(plan, k):
    for f in plan.folds:
        if f.number == k:
            return f
    raise ValueError('fold %d not in plan (have %s)'
                     % (k, sorted(f.number for f in plan.folds)))


def aggregate_fold_te(store, plan, k, cache=True):
    pids = _fold_by_number(plan, k).train.tolist()
    path = _aggregated_path('fold', k, pids, store.params)
    if cache and path.exists():
        log.info('fold %d TE aggregate: cache hit %s', k, path.name)
        return _load_aggregated(path)
    te_mean = store.aggregate(pids)
    if cache:
        _save_aggregated(path, te_mean, store.params)
    log.info('fold %d TE aggregate: %d train patients', k, len(pids))
    return te_mean


def aggregate_holdout_te(store, plan, cache=True):
    pids = plan.cv_pool_patients.tolist()
    path = _aggregated_path('holdout', '-', pids, store.params)
    if cache and path.exists():
        log.info('holdout TE aggregate: cache hit %s', path.name)
        return _load_aggregated(path)
    te_mean = store.aggregate(pids)
    if cache:
        _save_aggregated(path, te_mean, store.params)
    log.info('holdout TE aggregate: %d pool patients', len(pids))
    return te_mean



def validate_topology(topology):
    topo = dict(DEFAULT_TOPOLOGY)
    if topology:
        topo.update(topology)
    assert topo['mode'] in ('full', 'topk', 'threshold'), \
        "unknown mode: %s" % topo['mode']
    assert int(topo['k']) >= 0
    assert float(topo['threshold']) >= 0.0
    return {
        'mode': topo['mode'],
        'k': int(topo['k']),
        'threshold': float(topo['threshold']),
        'directed': bool(topo['directed']),
        'weighted': bool(topo['weighted']),
    }


def graph_for(te_mean, topology, n_nodes):
    topo = validate_topology(topology)
    return build_adjacency(te_mean, n_nodes, **topo)


def build_fold_graphs(store, plan, topology=None, modality='eeg_ecg', cache=True):
    assert modality in MODALITIES, "unknown modality: %s" % modality
    idx = node_indices(modality)
    n_nodes = len(idx)
    logs = {}
    for k in sorted(f.number for f in plan.folds):
        te = aggregate_fold_te(store, plan, k, cache=cache)[np.ix_(idx, idx)]
        logs[k] = graph_for(te, topology, n_nodes)
    te_holdout = aggregate_holdout_te(store, plan, cache=cache)[np.ix_(idx, idx)]
    logs['holdout'] = graph_for(te_holdout, topology, n_nodes)
    return logs


def sliced_te_means(store, plan, modality='eeg_ecg', cache=True):
    assert modality in MODALITIES, "unknown modality: %s" % modality
    idx = node_indices(modality)
    out = {}
    for k in sorted(f.number for f in plan.folds):
        out[k] = aggregate_fold_te(store, plan, k, cache=cache)[np.ix_(idx, idx)]
    out['holdout'] = aggregate_holdout_te(store,
                                          plan, cache=cache)[np.ix_(idx, idx)]
    return out



def _edge_stats(graph):
    ei, ew = graph
    n_edges = int(ei.shape[1])
    loops = int((ei[0] == ei[1]).sum())
    return (n_edges, loops, float(ew.min()), float(ew.max()))


def _print_graph_table(graphs):
    print('%-8s | %6s | %6s | %9s | %9s'
          % ('split', 'edges', 'loops', 'w_min', 'w_max'))
    for key in sorted(k for k in graphs if isinstance(k, int)):
        e, l, wmin, wmax = _edge_stats(graphs[key])
        print('%-8s | %6d | %6d | %9.3g | %9.3g' % ('fold %d' % key, e, l, wmin, wmax))
    e, l, wmin, wmax = _edge_stats(graphs['holdout'])
    print('%-8s | %6d | %6d | %9.3g | %9.3g' % ('holdout', e, l, wmin, wmax))


def main(argv=None):
    logging.basicConfig(level=logging.INFO,
                        format='%(asctime)s %(levelname)s %(message)s',
                        datefmt='%H:%M:%S', stream=sys.stdout, force=True)
    ap = argparse.ArgumentParser(description='Fold-level TE connectivity graphs')
    ap.add_argument('--modality', default='eeg_ecg', choices=MODALITIES)
    ap.add_argument('--mode', default='topk', choices=('full', 'topk', 'threshold'))
    ap.add_argument('--k', type=int, default=5)
    ap.add_argument('--threshold', type=float, default=0.0)
    ap.add_argument('--undirected', dest='directed', action='store_false',
                    default=True)
    ap.add_argument('--unweighted', dest='weighted', action='store_false',
                    default=True)
    ap.add_argument('--jobs', type=int, default=8)
    ap.add_argument('--limit', type=int, default=0,
                    help='smoke: mini plan over balanced N patients')
    ap.add_argument('--precompute', action='store_true',
                    help='full 273-patient labor (runs the real plan)')
    args = ap.parse_args(argv)

    topology = {'mode': args.mode, 'k': args.k, 'threshold': args.threshold,
                'directed': args.directed, 'weighted': args.weighted}

    from cv import build_plan, load_patient_outcomes

    if args.limit >= 20:
        md = load_patient_outcomes()
        half = args.limit // 2
        good = md[md['outcome_label'] == 0].iloc[:half]
        poor = md[md['outcome_label'] == 1].iloc[:half]
        df = pd.concat([good, poor])
        plan = build_plan(df, n_splits=3)
        store = precompute_plan_te(plan, jobs=4)
        graphs = build_fold_graphs(store, plan, topology, args.modality)
        print('smoke plan: %d patients (%d folds + holdout)'
              % (len(plan_patients(plan)), len(plan.folds)))
        _print_graph_table(graphs)
        print('smoke OK')
        return 0

    if args.precompute:
        df = load_patient_outcomes()
        plan = build_plan(df)
        store = precompute_plan_te(plan, jobs=args.jobs)
        graphs = build_fold_graphs(store, plan, topology, args.modality)
        _print_graph_table(graphs)
        print('precompute OK: %d patients in cache' % len(plan_patients(plan)))
        return 0

    print('nothing to do: use --precompute or --limit N (>=20)')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())