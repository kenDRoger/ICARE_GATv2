import argparse
import copy
import json
import logging
import os
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from cv import Fold, build_plan, load_patient_outcomes
from dataset import SignalClipDataset, fit_signal_scaler
from features.node_features import (MODALITIES, build_node_features,
                                    build_union_node_features)
import features.parquet_loader as pl
from graph.fold_graphs import (DEFAULT_TOPOLOGY, build_fold_graphs,
                               graph_for, plan_patients, precompute_plan_te,
                               sliced_te_means)
from hpo import (CV_TRIALS_DEFAULT, DEFAULT_SEARCH, SEARCHES, _parse_folds,
                 config_from_params, run_cv_search, run_fold_search)
from models.gat import GATv2Model
from models.rf_baseline import RfBaseline
from models.resnet1d import ResNet1D
from paths import (HPO_DIR, MODELS_DIR, PREDICTIONS_DIR, REPORTS_DIR,
                   ensure_dirs)
from samplers import make_class_weighted_sampler
from train import build_gat_data_list, fit, _resolve_device
from utils import compute_metrics, patient_level_probs, save_json, set_seed

log = logging.getLogger('icare_model.run_experiments')

SEED = 42
RF_N_ESTIMATORS = 300
RESNET_FIXED = {'channels': 32, 'depth': 3, 'dropout': 0.2, 'lr': 1e-3,
                'epochs': 100, 'patience': 10, 'batch_size': 32}
FINAL_EPOCH_PAD = 60



def _fold_by_number(plan, k):
    for f in plan.folds:
        if f.number == k:
            return f
    raise ValueError('fold %d not in plan (have %s)'
                     % (k, sorted(f.number for f in plan.folds)))


def _select_folds(plan, spec=None):
    avail = sorted(f.number for f in plan.folds)
    if not spec:
        return avail
    return [k for k in avail if k in _parse_folds(spec)]


def _fold_is_partial(plan, args):
    if not getattr(args, 'folds', None):
        return False
    return len(_select_folds(plan, args.folds)) < len(plan.folds)


def effective_model(model, n_splits=10):
    n = int(n_splits or 10)
    if n == 10 or not str(model).startswith('gat'):
        return model
    return str(model).replace('gat', 'gat_f8', 1)


def _run_tag(args):
    return effective_model('gat', getattr(args, 'n_folds', 10))


def _shard_tag(args):
    spec = str(args.folds or 'all').replace(' ', '')
    return 'f' + spec.replace(',', '_')


def _shard_path(directory, name, model, modality, seed, args):
    return directory / ('%s_%s_%s_s%d__shard-%s.json'
                        % (name, model, modality, seed, _shard_tag(args)))


def _patient_metrics(nfm, idx, clip_probs):
    clip_probs = np.asarray(clip_probs, dtype=float)
    clip_df = pd.DataFrame({'patient_id': nfm.patient_ids[idx],
                            'outcome': nfm.labels[idx]})
    pids, labels, probs = patient_level_probs(clip_df, clip_probs)
    return compute_metrics(labels, probs), pids, labels, probs


def _cv_report_payload(model, modality, seed, results, selection=None):
    folds_repr = {str(r['k']): {kk: vv for kk, vv in r.items() if kk != 'k'}
                  for r in results}
    aucs = [r['auc'] for r in results if np.isfinite(r['auc'])]
    report = {'model': model, 'modality': modality, 'seed': seed,
              'n_folds': len(results),
              'mean_auc': float(np.mean(aucs)) if aucs else None,
              'std_auc': float(np.std(aucs)) if aucs else None,
              'folds': folds_repr}
    if selection:
        report.update({
            'best_params': selection.get('best_params'),
            'n_trials': selection.get('n_trials'),
            'selection': selection.get('rule', 'cross_fold_mean'),
            'selection_mean_auc': selection.get('mean_auc'),
            'selection_std_auc': selection.get('std_auc'),
        })
    return report


def _shard_npz_path(directory, prefix, model, modality, seed, shard_args):
    if shard_args is None:
        return directory / ('%s_%s_%s_s%d.npz' % (prefix, model, modality, seed))
    return directory / ('%s_%s_%s_s%d__shard-%s.npz'
                        % (prefix, model, modality, seed, _shard_tag(shard_args)))


def _save_cv_report(model, modality, seed, results, shard_args=None,
                    selection=None):
    report = _cv_report_payload(model, modality, seed, results,
                                selection=selection)
    if shard_args is not None:
        save_json(_shard_path(REPORTS_DIR, 'cv', model, modality, seed, shard_args),
                  report)
    else:
        save_json(REPORTS_DIR / ('cv_%s_%s_s%d.json' % (model, modality, seed)),
                  report)
    return report


def _save_holdout(model, modality, seed, pids, labels, probs, metrics, extra,
                  shard_args=None):
    ensure_dirs()
    pids = np.asarray(pids, dtype=str).astype('<U4')
    labels = np.asarray(labels)
    probs = np.asarray(probs, dtype=float)
    npz_path = _shard_npz_path(PREDICTIONS_DIR, 'holdout', model, modality, seed,
                               shard_args)
    npz_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(npz_path, patient_id=pids, outcome=labels, prob=probs)
    report = {'model': model, 'modality': modality, 'seed': seed,
              'n_patients': int(len(pids)),
              'n_good': int((labels == 0).sum()),
              'n_poor': int((labels == 1).sum()),
              'auc': metrics.get('auc'),
              'auprc': metrics.get('auprc'),
              'balanced_accuracy': metrics.get('balanced_accuracy'),
              'sensitivity': metrics.get('sensitivity'),
              'specificity': metrics.get('specificity'),
              'f1': metrics.get('f1'),
              **extra}
    if shard_args is not None:
        save_json(_shard_path(REPORTS_DIR, 'holdout', model, modality, seed,
                              shard_args), report)
    else:
        save_json(REPORTS_DIR / ('holdout_%s_%s_s%d.json' % (model, modality, seed)),
                  report)
    return report


def _pool_val_parts(parts):
    if not parts:
        return None, None, None
    pids = np.concatenate([np.asarray(p[0], dtype=str) for p in parts]).astype('<U4')
    labels = np.concatenate([np.asarray(p[1], dtype=int) for p in parts])
    probs = np.concatenate([np.asarray(p[2], dtype=float) for p in parts])
    return pids, labels, probs

def _save_val_preds(model, modality, seed, parts, shard_args=None, folds=None):
    pids, labels, probs = _pool_val_parts(parts)
    if pids is None:
        log.warning('no val predictions collected for %s/%s', model, modality)
        return
    npz_path = _shard_npz_path(PREDICTIONS_DIR, 'val', model, modality, seed,
                               shard_args)
    npz_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {'patient_id': pids, 'outcome': labels, 'prob': probs}
    if folds is not None:
        f_arr = np.asarray(folds)
        if f_arr.ndim == 1 and len(f_arr) == len(pids):
            payload['fold'] = f_arr.astype(np.int64)
        elif len(folds) == len(parts):
            payload['fold'] = np.concatenate([
                np.full(len(np.asarray(p[0])), int(k), dtype=np.int64)
                for k, p in zip(folds, parts)])
    np.savez_compressed(npz_path, **payload)
    log.info('val predictions saved: %s (%d patients, %d good / %d poor)',
             npz_path.name, len(pids), int((labels == 0).sum()),
             int((labels == 1).sum()))



def _gat_predict(model, nfm, idx, edge_index, edge_weight, batch_size, device,
                 mil=False):
    from torch_geometric.loader import DataLoader as PyGDataLoader
    from train import BagDataset
    from torch_geometric.data import Batch
    data_list = build_gat_data_list(nfm, edge_index, edge_weight)
    model.eval()
    if mil:
        bags = BagDataset(data_list, idx)
        hi = np.asarray(idx).reshape(-1)
        probs = []
        with torch.no_grad():
            for bag_pid in bags.pids:
                bag = bags.bags[bag_pid]
                b = Batch.from_data_list(bag)
                pids_raw = b.get('patient_id') if hasattr(b, 'get') \
                    else getattr(b, 'patient_id')
                if isinstance(pids_raw, list):
                    bag_pid = int(np.asarray(pids_raw).reshape(-1)[0])
                else:
                    bag_pid = int(pids_raw)
                out = model(b.x.to(device), b.edge_index.to(device),
                            b.edge_weight.to(device), b.batch.to(device),
                            bag_pids=torch.full((b.x.size(0),), bag_pid,
                                                device=device))
                probs.append(float(out.reshape(-1)[0]))
        pids_np = np.asarray(bags.pids, dtype=nfm.patient_ids.dtype)
        labels_np = np.asarray(
            [nfm.labels[np.flatnonzero(nfm.patient_ids == p)[0]]
             for p in bags.pids])
        from utils import compute_metrics
        metrics = compute_metrics(
            np.asarray(labels_np, dtype=int), np.asarray(probs))
        return metrics, pids_np, labels_np, np.asarray(probs)
    loader = PyGDataLoader([data_list[i] for i in idx],
                           batch_size=batch_size, shuffle=False)
    probs = []
    with torch.no_grad():
        for b in loader:
            out = model(b.x.to(device), b.edge_index.to(device),
                        b.edge_weight.to(device), b.batch.to(device))
            probs.append(out.cpu().numpy())
    clip_probs = np.concatenate(probs) if probs else np.array([])
    metrics, pids, labels, probs_p = _patient_metrics(nfm, idx, clip_probs)
    return metrics, pids, labels, probs_p


def _refit_fold_gat(k, plan, nfm, graphs, args, params, te_mean_k=None):
    fold = _fold_by_number(plan, k)
    model_kwargs, cfg = config_from_params(params)
    cfg['sampler_seed'] = args.seed + 1000 * int(k)
    if getattr(args, 'long_epochs', False):
        cfg['max_epochs'] = max(int(cfg['max_epochs']), 400)
    if getattr(args, 'swa', False):
        cfg['swa_epochs'] = 10
    if getattr(args, 'ls', False):
        cfg['label_smoothing'] = 0.1
    if getattr(args, 'sym_edges', False):
        pass
    if getattr(args, 'dropedge', False):
        cfg['dropedge_p'] = 0.15
    if getattr(args, 'focal', False):
        cfg['focal_gamma'] = 2.0
        cfg['pos_weight'] = 2
    model = _build_gat(model_kwargs, args, nfm=nfm)
    ei, ew = _fold_graph(graphs, params, te_mean_k, k, nfm.n_nodes)
    res = fit(model, nfm, fold, ei, ew, config=cfg, device=args.device,
              history_path=REPORTS_DIR / ('gat_%s_fold%d_history_s%d.json'
                                          % (args.modality, k, args.seed)))
    ensure_dirs()
    fname = MODELS_DIR / ('gat_%s_fold%d_s%d.pt' % (args.modality, k, args.seed))
    fname.parent.mkdir(parents=True, exist_ok=True)
    torch.save(res.best_state, fname)
    ranking = {'k': k, 'best_params': params, 'auc': float(res.metrics.get('auc')),
               'best_epoch': int(res.best_epoch),
               'n_train': int(len(fold.train)), 'n_val': int(len(fold.val)),
               'sampler_seed': int(cfg['sampler_seed']),
               'model_file': str(fname)}
    val_idx = plan.clips_for(fold.val, nfm)
    _, v_pids, v_labels, v_probs = _gat_predict(
        res.model, nfm, val_idx, ei, ew, cfg['batch_size'], args.device,
        mil=bool(getattr(args, 'mil', False)))
    return ranking, (v_pids, v_labels, v_probs)


def _refit_pool_size(args):
    n = int(getattr(args, 'refit_workers', 0) or 0)
    return max(0, min(n, 4))


def _cv_search_selection(args, plan, nfm, graphs, te_mean_k=None,
                         folds=None):
    cv = run_cv_search(
        nfm, graphs, plan, n_trials=int(getattr(args, 'trials', 0)),
        seed=int(args.seed), device=args.device, folds=folds,
        include_late=bool(getattr(args, 'late_window', False)),
        topology_hpo=bool(getattr(args, 'topology_hpo', False)),
        te_mean_k=te_mean_k,
        edge_feature=bool(getattr(args, 'edge_feature', False)),
        tag=('_mlp' if getattr(args, 'mlp_control', False) else ''),
        delta_features=bool(getattr(args, 'delta_features', False)),
        pos_weight_hpo=bool(getattr(args, 'pos_weight_hpo', False)),
        label_smoothing=(0.1 if getattr(args, 'ls', False) else 0.0),
        modality=getattr(args, 'modality', 'eeg_ecg'))
    if not cv.best_params:
        raise RuntimeError('cross-fold HPO produced no best_params')
    return {'rule': 'cross_fold_mean',
            'best_params': dict(cv.best_params),
            'mean_auc': float(cv.best_auc),
            'std_auc': float(cv.best_std),
            'n_trials': int(cv.n_trials),
            'best_trial': int(cv.best_number),
            'fold_aucs': list(cv.fold_aucs)}


def _run_gat_folds(modality, args, plan, nfm, graphs, shared=None,
                   te_mean_k=None):
    if getattr(args, 'sym_edges', False):
        graphs = {k: _symmetrise_graph(g) for k, g in graphs.items()}
    results = []
    val_parts = []
    fold_ids = []
    folds = _select_folds(plan, args.folds)
    selection = None
    if shared is None and args.search == 'optuna':
        if _fold_is_partial(plan, args) and int(args.trials) > 0:
            raise SystemExit(
                '--folds cannot shard the cross-fold HPO: the single gat_cv '
                'study scores the WHOLE plan, so two shards would optimise '
                'different objectives into one study DB. Run one full-plan '
                'search, then reuse it from the shards with --trials 0 '
                '(shards still write only their own fold reports).')
        log.info('=== cross-fold HPO: ONE gat_cv study over %d fold(s), '
                 'selection = mean validation AUC ===', len(plan.folds))
        selection = _cv_search_selection(args, plan, nfm, graphs,
                                         te_mean_k=te_mean_k, folds=None)
        shared = {k: dict(selection['best_params']) for k in folds}
        log.info('=== cross-fold winner: mean AUC %.4f +/- %.4f over %d '
                 'trial(s); refitting the plan folds ===',
                 selection['mean_auc'], selection['std_auc'],
                 selection['n_trials'])
    _workers = _refit_pool_size(args) if shared is not None else 0
    if _workers >= 2 and len(folds) >= 2:
        import concurrent.futures as _cf
        import multiprocessing as _mp
        ctx = _mp.get_context('spawn')
        plan_f = plan
        with _cf.ProcessPoolExecutor(max_workers=_workers,
                                     mp_context=ctx) as pool:
            futs = {int(k): pool.submit(_shared_refit_worker, k, plan,
                                        nfm, graphs, args, shared[int(k)],
                                        te_mean_k)
                    for k in folds}
            ordered = {k: futs[k].result() for k in folds}
        for k in folds:
            ranking, val_preds = ordered[k]
            results.append(ranking)
            val_parts.append(val_preds)
            fold_ids.append(int(k))
        return results, val_parts, fold_ids, selection
    for k in folds:
        if shared is None:
            log.info('=== fold %d: GAT HPO (%s backend) ===', k, args.search)
            res = run_fold_search(k, nfm, graphs, plan, search=args.search,
                                  n_trials=args.trials,
                                  max_combos=args.max_combos, seed=args.seed,
                                  pos_weight_hpo=bool(getattr(
                                      args, 'pos_weight_hpo', False)),
                                  device=args.device,
                                  include_late=bool(
                                      getattr(args, 'late_window', False)),
                                  topology_hpo=bool(
                                      getattr(args, 'topology_hpo', False)),
                                  te_mean_k=te_mean_k,
                                  edge_feature=bool(
                                      getattr(args, 'edge_feature', False)),
                                  delta_features=bool(
                                      getattr(args, 'delta_features', False)),
                                  tag=('_mlp' if getattr(args, 'mlp_control',
                                                          False) else ''),
                                  modality=getattr(args, 'modality', 'eeg_ecg'))
            params = dict(res.best_params)
        else:
            params = shared[k]
            if selection is not None:
                log.info('=== fold %d: GAT refit (cross-fold mean config) ===',
                         k)
            else:
                log.info('=== fold %d: GAT refit (shared eeg_ecg config) ===', k)
        ranking, val_preds = _refit_fold_gat(k, plan, nfm, graphs, args,
                                             params, te_mean_k=te_mean_k)
        results.append(ranking)
        val_parts.append(val_preds)
        fold_ids.append(int(k))
    return results, val_parts, fold_ids, selection


def _shared_refit_worker(k, plan, nfm, graphs, args, params, te_mean_k):
    from utils import set_seed
    set_seed(args.seed + 1000 * int(k))
    return _refit_fold_gat(k, plan, nfm, graphs, args, params,
                           te_mean_k=te_mean_k)


def _final_holdout_gat(modality, args, plan, nfm, graphs, results,
                       te_mean_k=None, model_tag='gat', selection=None):
    valid = [r for r in results if np.isfinite(r['auc'])]
    if not valid:
        log.warning('no finite fold AUC; skipping holdout refit')
        return None
    if selection and selection.get('best_params'):
        params = selection['best_params']
        best_epoch = int(np.median([int(r['best_epoch']) for r in valid]))
        extra = {'best_epoch': best_epoch,
                 'selection': selection.get('rule', 'cross_fold_mean'),
                 'best_params': params,
                 'selection_mean_auc': selection.get('mean_auc'),
                 'selection_std_auc': selection.get('std_auc'),
                 'n_trials': selection.get('n_trials'),
                 'n_pool_train': int(len(plan.cv_pool_patients))}
    else:
        best = max(valid, key=lambda r: r['auc'])
        params = best['best_params']
        best_epoch = int(best['best_epoch'])
        extra = {'best_fold': int(best['k']), 'best_fold_auc': best['auc'],
                 'best_epoch': best_epoch,
                 'n_pool_train': int(len(plan.cv_pool_patients))}

    model_kwargs, cfg = config_from_params(params)
    cfg['max_epochs'] = best_epoch
    cfg['patience'] = best_epoch + FINAL_EPOCH_PAD
    cfg['sampler_seed'] = args.seed
    model = _build_gat(model_kwargs, args, nfm=nfm)
    pool_fold = Fold(number=0, train=plan.cv_pool_patients,
                     val=plan.cv_pool_patients)
    ei, ew = _fold_graph(graphs, params, te_mean_k, 'holdout',
                         nfm.n_nodes)
    pool_history = ('gat_pool_history_s%d.json' % args.seed
                    if modality == 'eeg_ecg' else
                    'gat_%s_pool_history_s%d.json' % (modality, args.seed))
    res = fit(model, nfm, pool_fold, ei, ew, config=cfg, device=args.device,
              history_path=REPORTS_DIR / pool_history)
    ensure_dirs()
    final_path = MODELS_DIR / ('%s_%s_final_s%d.pt'
                               % (model_tag, modality, args.seed))
    final_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(res.best_state, final_path)

    test_idx = plan.clips_for(plan.test_patients, nfm)
    metrics, pids, labels, probs = _gat_predict(
        res.model, nfm, test_idx, ei, ew, cfg['batch_size'], args.device,
        mil=bool(getattr(args, 'mil', False)))
    return _save_holdout(model_tag, modality, args.seed, pids, labels, probs,
                         metrics, extra)


def _build_gat(model_kwargs, args, nfm=None, **extra):
    kw = dict(model_kwargs)
    if nfm is not None:
        kw['in_channels'] = int(nfm.n_features_per_node)
    if getattr(args, 'edge_feature', False):
        kw['edge_feature'] = True
    kw.update(extra)
    return GATv2Model(**kw)


def _self_loop_graphs(n_nodes):
    import torch
    ei = torch.arange(n_nodes, dtype=torch.long) \
        .unsqueeze(0).repeat(2, 1)
    ew = torch.ones(n_nodes)
    return ei, ew


def _symmetrise_graph(graph):
    ei, ew = graph
    if ei.shape[0] == 2:
        ei2 = ei
    elif ei.shape[1] == 2:
        ei2 = ei.T
    else:
        raise ValueError('sym-edges: unexpected edge_index shape %s'
                         % (ei.shape,))
    ew_a = np.asarray(ew).reshape(-1)
    n = int(ei2.shape[1])
    ei = ei2
    ew_arr = ew_a
    pairs = {}
    for j in range(n):
        pairs[(int(ei[0][j]), int(ei[1][j]))] = float(ew[j])
    cols, rows, done = [], [], set()
    for j in range(n):
        a, b = int(ei[0][j]), int(ei[1][j])
        if (a, b) in done:
            continue
        done.add((a, b))
        wa = pairs[(a, b)]
        wb = pairs.get((b, a))
        if wb is None:
            wt = wa / 2.0
            cols.extend([(a, b), (b, a)])
            rows.extend([wt, wt])
        else:
            done.add((b, a))
            wt = (wa + wb) / 2.0
            cols.append((a, b))
            rows.append(wt)
            cols.append((b, a))
            rows.append(wt)
    if hasattr(ei, 'numpy'):
        e = torch.tensor(cols, dtype=ei.dtype,
                         device=ei.device).t().contiguous()
        w = torch.tensor(rows, dtype=torch.as_tensor(ew_arr).dtype,
                         device=ei.device)
    else:
        e = np.asarray(cols, dtype=ei.dtype).T.copy()
        w = np.asarray(rows, dtype=ew_arr.dtype)
    return e, w


def _fold_graph(graphs, params, te_mean, k, n_nodes):
    if not ('topo_k' in params or 'topo_mode' in params):
        return graphs[k]
    if te_mean is None or k not in te_mean:
        raise ValueError('--topology-hpo refit requires sliced_te_means for '
                         'fold %d (pass --topology-hpo through)' % k)
    topo = {kk[len('topo_'):]: params[kk] for kk in params
            if kk.startswith('topo_')}
    return graph_for(te_mean[k], topo, int(n_nodes))


def _save_gat_shard(modality, args, results, val_parts, folds=None,
                    selection=None):
    _mod = effective_model('gat', getattr(args, 'n_folds', 10))
    report = _cv_report_payload(_mod, modality, args.seed, results,
                                selection=selection)
    save_json(_shard_path(REPORTS_DIR, 'cv', _mod, modality, args.seed, args),
              report)

    npz_path = PREDICTIONS_DIR / ('val_%s_%s_s%d__shard-%s.npz'
                                  % (_mod, modality, args.seed, _shard_tag(args)))
    npz_path.parent.mkdir(parents=True, exist_ok=True)
    pids, labels, probs = _pool_val_parts(val_parts)
    if pids is None:
        log.warning('no val predictions collected for %s/%s shard %s',
                    _mod, modality, _shard_tag(args))
    else:
        payload = {'patient_id': pids, 'outcome': labels, 'prob': probs}
        if folds is not None and len(folds) == len(val_parts):
            payload['fold'] = np.concatenate([
                np.full(len(np.asarray(p[0])), int(k), dtype=np.int64)
                for k, p in zip(folds, val_parts)])
        np.savez_compressed(npz_path, **payload)
        log.info('val predictions saved: %s (%d patients, %d good / %d poor)',
                 npz_path.name, len(pids), int((labels == 0).sum()),
                 int((labels == 1).sum()))


def run_gat_modality(modality, args, plan, sub, store, shared=None):
    prev = args.modality
    args.modality = modality
    def save_model(model):
        return effective_model('gat', getattr(args, 'n_folds', 10))
    try:
        if getattr(args, 'long_epochs', False) and getattr(args, 'folds', None):
            raise ValueError('--long-epochs is full-plan-only (no --folds): '
                             'the extended refit replays the whole plan')
        if ((getattr(args, 'mil', False) or getattr(args, 'long_epochs', False))
                and getattr(args, 'folds', None)):
            raise ValueError('--mil is full-plan-only (no --folds): the '
                             'bag-level refit replays the whole plan')
        _refit_only = (getattr(args, 'mil', False)
                       or getattr(args, 'long_epochs', False)
                       or getattr(args, 'swa', False)
                       or getattr(args, 'ls', False)
                       or getattr(args, 'dropedge', False)
                       or getattr(args, 'sym_edges', False)
                       or getattr(args, 'focal', False))
        if _refit_only:
            _mech = ('MIL' if getattr(args, 'mil', False)
                     else 'SWA' if getattr(args, 'swa', False)
                     else 'LS' if getattr(args, 'ls', False)
                     else 'DE' if getattr(args, 'dropedge', False)
                     else 'SYM' if getattr(args, 'sym_edges', False)
                     else 'FOCAL' if getattr(args, 'focal', False)
                     else 'long-epochs')
            import json as _json
            if shared is None:
                base_name = effective_model('gat',
                                            getattr(args, 'n_folds', 10))
                base_path = REPORTS_DIR / ('cv_%s_%s_s%d.json'
                                           % (base_name, modality, args.seed))
                if not base_path.exists():
                    raise SystemExit('%s refit needs the canonical config '
                                     'report %s (git-tracked; restore with '
                                     'git checkout -- if missing)'
                                     % (_mech, base_path))
                payload = _json.loads(base_path.read_text())
                shared = {int(k): v['best_params']
                          for k, v in payload['folds'].items()}
                log.info('%s: refitting %d fold(s) from %s',
                         _mech, len(shared), base_path.name)
            else:
                log.info('%s: refitting %d fold(s) from the caller-shared '
                         'winner configs (%s)',
                         _mech, len(shared),
                         'multimodal eeg_ecg winners')
        nfm = _build_nfm(sub, modality, args)
        topology_hpo = bool(getattr(args, 'topology_hpo', False))
        if topology_hpo and getattr(args, 'mlp_control', False):
            raise ValueError('--mlp-control removes the graph; it cannot be '
                             'combined with --topology-hpo')
        if getattr(args, 'mlp_control', False) and getattr(args, 'folds', None):
            raise ValueError('--mlp-control is full-plan-only (no --folds): '
                             'shard outputs would collide across modes')
        if getattr(args, 'mlp_control', False):
            g = _self_loop_graphs(nfm.n_nodes)
            graphs = {k: g for k in
                      list(range(1, len(plan.folds) + 1)) + ['holdout']}
            te_mean_k = None
        else:
            te_mean_k = None
            if topology_hpo:
                if shared is not None:
                    raise ValueError('--topology-hpo is incompatible with '
                                     '--ablation (shared refits replay the '
                                     'eeg_ecg winner)')
                te_mean_k = sliced_te_means(store, plan, modality)
            graphs = build_fold_graphs(store, plan, DEFAULT_TOPOLOGY, modality)
        results, val_parts, fold_ids, selection = _run_gat_folds(
            modality, args, plan, nfm, graphs, shared=shared,
            te_mean_k=te_mean_k)
        if selection is not None:
            args._cv_selection = selection
        if _fold_is_partial(plan, args) or args.no_final:
            partial = _fold_is_partial(plan, args)
            if partial:
                _save_gat_shard(modality, args, results, val_parts,
                                folds=fold_ids, selection=selection)
            else:
                _save_cv_report(save_model('gat'), modality, args.seed, results,
                                selection=selection)
                _save_val_preds(save_model('gat'), modality, args.seed, val_parts, folds=fold_ids)
            log.info('shard %s: %d fold(s) done%s', _shard_tag(args),
                     len(results),
                     ' (final refit skipped)' if args.no_final else '')
            return results
        _save_cv_report(save_model('gat'), modality, args.seed, results,
                        selection=selection)
        _save_val_preds(save_model('gat'), modality, args.seed, val_parts, folds=fold_ids)
        _final_holdout_gat(modality, args, plan, nfm, graphs, results,
                           te_mean_k=te_mean_k, model_tag=save_model('gat'),
                           selection=selection)
        return results
    finally:
        args.modality = prev



def _build_nfm(sub, modality, args):
    from features.node_features import build_training_nfm
    return build_training_nfm(sub, modality,
                              include_late=bool(getattr(args, 'late_window', False)),
                              delta_features=bool(getattr(args, 'delta_features', False)))


def _build_nfm_late(sub, modality):
    from types import SimpleNamespace
    return _build_nfm(sub, modality, SimpleNamespace(late_window=True))


def _rf_design(nfm):
    return nfm.node_features().reshape(nfm.n_clips, -1), nfm.labels


def _rf_metrics_for(X, y, nfm, fit_idx, pred_idx, seed,
                    return_model=False):
    clf = RfBaseline(n_estimators=RF_N_ESTIMATORS, random_state=seed)
    clf.fit(X[fit_idx], y[fit_idx])
    probs = clf.predict_proba(X[pred_idx])
    metrics = _patient_metrics(nfm, pred_idx, probs)
    return (*metrics, clf) if return_model else metrics


def run_rf_modality(modality, args, plan, sub, store=None):
    nfm = _build_nfm(sub, modality, args)
    X, y = _rf_design(nfm)

    results = []
    val_parts = []
    fold_ids = []
    for k in _select_folds(plan, args.folds):
        fold = _fold_by_number(plan, k)
        tr = plan.clips_for(fold.train, nfm)
        va = plan.clips_for(fold.val, nfm)
        metrics, v_pids, v_labels, v_probs = _rf_metrics_for(
            X, y, nfm, tr, va, args.seed)
        results.append({'k': k, 'auc': float(metrics.get('auc')),
                        'n_train': int(len(tr)), 'n_val': int(len(va))})
        val_parts.append((v_pids, v_labels, v_probs))
        fold_ids.append(int(k))
        log.info('fold %d RF val AUC %.4f', k, metrics.get('auc'))

    partial = _fold_is_partial(plan, args)
    shard_args = args if partial else None
    _save_cv_report('rf', modality, args.seed, results, shard_args=shard_args)
    _save_val_preds('rf', modality, args.seed, val_parts, shard_args=shard_args,
                    folds=fold_ids)

    if not args.no_final and not partial:
        pool_idx = plan.clips_for(plan.cv_pool_patients, nfm)
        metrics, pids, labels, probs, clf = _rf_metrics_for(
            X, y, nfm, pool_idx, plan.clips_for(plan.test_patients, nfm),
            args.seed, return_model=True)
        _save_holdout('rf', modality, args.seed, pids, labels, probs, metrics,
                      {'n_pool_train': int(len(pool_idx))}, shard_args=shard_args)
        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        torch.save({
            'model_type': 'random_forest',
            'model': clf,
            'modality': modality,
            'seed': int(args.seed),
            'n_estimators': RF_N_ESTIMATORS,
            'n_pool_train_clips': int(len(pool_idx)),
        }, MODELS_DIR / ('rf_%s_final_s%d.pt' % (modality, args.seed)))
        log.info('rf holdout AUC %.4f (%d patients)', metrics.get('auc'),
                 len(plan.test_patients))
    return results



class _XyDataset:

    def __init__(self, ds):
        self.ds = ds

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, i):
        x, y, _, _ = self.ds[i]
        return x, y


class _TensorXYLoader:
    def __init__(self, dataset, sampler, batch_size, device, host=False):
        stacked = torch.stack([item for item in
                               (dataset[i][0] for i in range(len(dataset)))])
        self.x = stacked if host else stacked.to(device)
        y = np.asarray(dataset.labels, dtype=np.float32).reshape(-1, 1)
        y_t = torch.from_numpy(y)
        self.y = y_t if host else y_t.to(device)
        self.sampler = sampler
        self.bs = int(batch_size)
        self.device = device
        self.host = bool(host)

    def __iter__(self):
        if self.sampler is None:
            idxs = list(range(len(self.x)))
        else:
            idxs = list(iter(self.sampler))
        for s in range(0, len(idxs), self.bs):
            if self.host:
                b = torch.as_tensor(idxs[s:s + self.bs])
            else:
                b = torch.as_tensor(idxs[s:s + self.bs],
                                   device=self.device if self.device.type == 'cuda' else None)
            yield self.x[b], self.y[b]

    def __len__(self):
        return (len(self.x) + self.bs - 1) // self.bs


def make_host_xy_loader(dataset, sampler, batch_size, device):
    return _TensorXYLoader(dataset, sampler, batch_size, device, host=True)


def _resnet_in_channels(modality, mask_concat):
    n_nodes = {'eeg': 19, 'ecg': 1, 'eeg_ecg': 20}[modality]
    return n_nodes * (2 if mask_concat else 1)


def _evaluate_resnet(model, loader, dataset, device):
    model.eval()
    probs_all, pids_all, labels_all, start = [], [], [], 0
    with torch.no_grad():
        for x, _ in loader:
            out = model(x.to(device)).cpu().numpy()
            probs_all.append(out)
            n = out.shape[0]
            pids_all.extend(pid for pid, _ in dataset.rows[start:start + n])
            labels_all.extend(dataset.labels[start:start + n])
            start += n
    if not probs_all:
        return {'auc': float('nan')}, None
    clip_probs = np.concatenate(probs_all)
    clip_df = pd.DataFrame({'patient_id': pids_all, 'outcome': labels_all})
    _, labels_p, probs_p = patient_level_probs(clip_df, clip_probs)
    return compute_metrics(labels_p, probs_p), clip_probs


def _fit_resnet(model, train_loader, val_loader, val_dataset, config, device,
                max_epochs=None, halving=None):
    set_seed(int(config['sampler_seed']))
    model = model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config['lr'],
                                 weight_decay=float(config.get('weight_decay', 0.0)))
    best_auc = float('-inf')
    best_epoch = 0
    best_state = copy.deepcopy(model.state_dict())
    patience_left = int(config['patience'])
    history = []
    n_epochs = int(config['epochs'] if max_epochs is None else max_epochs)

    for epoch in range(1, n_epochs + 1):
        model.train()
        loss_sum, total_n = None, 0
        for x, y in train_loader:
            x = x.to(device)
            y = y.to(device).view(-1)
            out = model(x)
            loss = F.binary_cross_entropy(out, y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            step = loss.detach() * y.size(0)
            loss_sum = step if loss_sum is None else loss_sum + step
            total_n += y.size(0)
        total_loss = float(loss_sum) if loss_sum is not None else 0.0
        total_loss /= max(total_n, 1)

        row = {'epoch': epoch, 'train_loss': total_loss}
        if val_loader is not None:
            metrics, _ = _evaluate_resnet(model, val_loader, val_dataset, device)
            auc = metrics['auc']
            improved = bool(np.isfinite(auc) and auc > best_auc)
            if improved:
                best_auc = auc
                best_epoch = epoch
                best_state = copy.deepcopy(model.state_dict())
                patience_left = int(config['patience'])
            else:
                patience_left -= 1
            row.update({'val_auc': auc, 'best_auc': best_auc,
                        'best_epoch': best_epoch, 'patience': patience_left})
            log.info('resnet epoch %3d | loss %.4f | val auc %.4f | best %.4f (ep %d)',
                     epoch, row['train_loss'], auc,
                     best_auc if np.isfinite(best_auc) else float('nan'),
                     best_epoch)
            if halving is not None and halving(epoch, float(auc)):
                row['halved'] = True
                log.info('resnet successive-halving stop at epoch %d', epoch)
                history.append(row)
                break
            if patience_left <= 0:
                log.info('resnet early stop at epoch %d', epoch)
                break
        else:
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            log.info('resnet epoch %3d | loss %.4f', epoch, row['train_loss'])
        history.append(row)

    model.load_state_dict(best_state)
    return {'model': model, 'best_auc': best_auc, 'best_epoch': best_epoch,
            'history': history, 'best_state': best_state}


def _resnet_clip_rows(nfm, idx):
    rows = [(str(pid), int(clip) - 1)
            for pid, clip in zip(nfm.patient_ids[idx], nfm.clip_ids[idx])]
    return rows, nfm.labels[idx]


def _subset_provider(dataset, indices):
    class _Subset:
        def __init__(self, ds, idx):
            self.ds = ds
            self.idx = np.asarray(idx)

        def __len__(self):
            return len(self.idx)

        def __getitem__(self, i):
            return self.ds[int(self.idx[i])]

    return _Subset(dataset, indices)


def _resnet_cfg(args, k, overrides=None):
    cfg = dict(RESNET_FIXED)
    if getattr(args, 'epochs', 0):
        cfg['epochs'] = int(args.epochs)
    if overrides:
        cfg.update(overrides)
    cfg['sampler_seed'] = args.seed + 1000 * int(k) if k else args.seed
    return cfg


def run_resnet_modality(modality, args, plan, sub, store=None):
    nfm = _build_nfm(sub, modality, args)
    in_ch = _resnet_in_channels(modality, args.mask_concat)
    final_only = bool(getattr(args, 'final_only', False))
    shard_args = None
    if final_only:
        cv_path = REPORTS_DIR / ('cv_resnet_%s_s%d.json' % (modality, args.seed))
        val_path = PREDICTIONS_DIR / ('val_resnet_%s_s%d.npz'
                                      % (modality, args.seed))
        if not cv_path.is_file() or not val_path.is_file():
            raise SystemExit('final-only requires merged CV artifacts: %s and %s'
                             % (cv_path, val_path))
        payload = json.loads(cv_path.read_text(encoding='utf-8'))
        expected = sorted(f.number for f in plan.folds)
        got = sorted(int(k) for k in payload.get('folds', {}))
        if payload.get('n_folds') != len(expected) or got != expected:
            raise SystemExit('final-only: canonical CV report is incomplete '
                             '(%s != %s)' % (got, expected))
        with np.load(val_path) as data:
            if not {'patient_id', 'outcome', 'prob'} <= set(data.files):
                raise SystemExit('final-only: canonical val npz is invalid')
            if 'fold' not in data.files:
                raise SystemExit('final-only: canonical val npz has no fold tags')
            vpids = data['patient_id'].astype(str)
            vprob = np.asarray(data['prob'], dtype=float)
            vfold = data['fold'].astype(int)
            if (len(vpids) == 0 or len(vpids) != len(vprob)
                    or len(vpids) != len(data['outcome'])
                    or set(vpids.tolist())
                    != set(str(p) for p in plan.cv_pool_patients)
                    or sorted(int(x) for x in np.unique(vfold)) != expected
                    or not np.isfinite(vprob).all()
                    or (vprob < 0).any() or (vprob > 1).any()):
                raise SystemExit('final-only: canonical val npz is incomplete '
                                 'or corrupt')
        final_path = MODELS_DIR / ('resnet_%s_final_s%d.pt'
                                   % (modality, args.seed))
        hold_path = PREDICTIONS_DIR / ('holdout_resnet_%s_s%d.npz'
                                       % (modality, args.seed))
        hold_rep = REPORTS_DIR / ('holdout_resnet_%s_s%d.json'
                                  % (modality, args.seed))
        for path in (final_path, hold_path, hold_rep):
            if path.exists():
                raise SystemExit('final-only refuses to overwrite existing '
                                 'artifact: %s' % path)
    rows_all, labels_all = _resnet_clip_rows(nfm, np.arange(nfm.n_clips))
    full_ds = SignalClipDataset(rows_all, labels_all, modality=modality,
                                mask_concat=args.mask_concat)

    results = []
    val_parts = []
    fold_ids = []
    partial = False if final_only else _fold_is_partial(plan, args)
    if not final_only:
        for k in _select_folds(plan, args.folds):
            fold = _fold_by_number(plan, k)
            tr, va = plan.clips_for(fold.train, nfm), plan.clips_for(fold.val, nfm)
            train_rows, train_labels = _resnet_clip_rows(nfm, tr)
            val_rows, val_labels = _resnet_clip_rows(nfm, va)

            scaler = fit_signal_scaler(_subset_provider(full_ds, tr),
                                       modality=modality,
                                       mask_concat=args.mask_concat)
            train_ds = SignalClipDataset(train_rows, train_labels,
                                         modality=modality,
                                         mask_concat=args.mask_concat, scaler=scaler)
            val_ds = SignalClipDataset(val_rows, val_labels, modality=modality,
                                       mask_concat=args.mask_concat, scaler=scaler)
            cfg = _resnet_cfg(args, k)
            sampler = make_class_weighted_sampler(train_labels,
                                                  seed=cfg['sampler_seed'])
            train_loader = _TensorXYLoader(train_ds, sampler, cfg['batch_size'],
                                           args.device)
            val_loader = _TensorXYLoader(val_ds, None, cfg['batch_size'],
                                         args.device)

            model = ResNet1D(in_channels=in_ch, channels=cfg['channels'],
                             depth=cfg['depth'], dropout=cfg['dropout'])
            fitted = _fit_resnet(model, train_loader, val_loader, val_ds, cfg,
                                 args.device)
            results.append({'k': k, 'auc': float(fitted['best_auc']),
                            'best_epoch': int(fitted['best_epoch']),
                            'n_train': int(len(tr)), 'n_val': int(len(va))})
            log.info('fold %d resnet val AUC %.4f (ep %d)', k,
                     fitted['best_auc'], fitted['best_epoch'])

            _, val_clip = _evaluate_resnet(fitted['model'], val_loader, val_ds,
                                           args.device)
            if val_clip is not None:
                val_df = pd.DataFrame({'patient_id': [p for p, _ in val_rows],
                                       'outcome': val_labels})
                v_pids, v_labels, v_probs = patient_level_probs(val_df,
                                                                val_clip)
                val_parts.append((v_pids, v_labels, v_probs))
                fold_ids.append(int(k))
            del train_loader, val_loader, val_clip
            if args.device.type == 'cuda':
                torch.cuda.empty_cache()

        shard_args = args if partial else None
        _save_cv_report('resnet', modality, args.seed, results,
                        shard_args=shard_args)
        _save_val_preds('resnet', modality, args.seed, val_parts,
                        shard_args=shard_args, folds=fold_ids)

    if not args.no_final and not partial:
        pool_idx = plan.clips_for(plan.cv_pool_patients, nfm)
        test_idx = plan.clips_for(plan.test_patients, nfm)
        pool_rows, pool_labels = _resnet_clip_rows(nfm, pool_idx)
        test_rows, test_labels = _resnet_clip_rows(nfm, test_idx)
        pool_scaler = fit_signal_scaler(_subset_provider(full_ds, pool_idx),
                                        modality=modality,
                                        mask_concat=args.mask_concat)
        pool_ds = SignalClipDataset(pool_rows, pool_labels, modality=modality,
                                    mask_concat=args.mask_concat,
                                    scaler=pool_scaler)
        cfg = _resnet_cfg(args, 0)
        sampler = make_class_weighted_sampler(pool_labels, seed=cfg['sampler_seed'])
        pool_loader = _TensorXYLoader(pool_ds, sampler, cfg['batch_size'],
                                      args.device)
        model = ResNet1D(in_channels=in_ch, channels=cfg['channels'],
                         depth=cfg['depth'], dropout=cfg['dropout'])
        fitted = _fit_resnet(model, pool_loader, None, None, cfg, args.device)
        ensure_dirs()
        final_path = MODELS_DIR / ('resnet_%s_final_s%d.pt' % (modality, args.seed))
        final_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(fitted['best_state'], final_path)

        test_ds = SignalClipDataset(test_rows, test_labels, modality=modality,
                                    mask_concat=args.mask_concat,
                                    scaler=pool_scaler)
        test_loader = _TensorXYLoader(test_ds, None, cfg['batch_size'],
                                      args.device)
        metrics, clip_probs = _evaluate_resnet(model, test_loader, test_ds,
                                               args.device)
        clip_df = pd.DataFrame({'patient_id': [p for p, _ in test_rows],
                                'outcome': test_labels})
        pids, labels, probs = patient_level_probs(clip_df, clip_probs)
        _save_holdout('resnet', modality, args.seed, pids, labels, probs,
                      metrics, {'n_pool_train': int(len(pool_idx))},
                      shard_args=shard_args)
        log.info('resnet holdout AUC %.4f (%d patients)', metrics['auc'],
                 len(plan.test_patients))
    return results




def _shard_report_paths(model, modality, seed):
    pattern = 'cv_%s_%s_s%d__shard-*.json' % (model, modality, seed)
    return sorted(REPORTS_DIR.glob(pattern))


def _shard_val_npz_paths(model, modality, seed):
    pattern = 'val_%s_%s_s%d__shard-*.npz' % (model, modality, seed)
    return sorted(PREDICTIONS_DIR.glob(pattern))


def merge_gat_shards(modality, seed, n_folds=10, model=None):
    if model is None or model == 'gat':
        model = effective_model('gat', n_folds)
    reports = _shard_report_paths(model, modality, seed)
    if not reports:
        raise SystemExit('no %s shard reports found for %s/%s seed %d'
                         % (model, model, modality, seed))

    folds = {}
    selection = None
    for path in reports:
        payload = json.loads(path.read_text(encoding='utf-8'))
        if selection is None and payload.get('best_params'):
            selection = {'rule': payload.get('selection', 'cross_fold_mean'),
                         'best_params': payload['best_params'],
                         'mean_auc': payload.get('selection_mean_auc'),
                         'std_auc': payload.get('selection_std_auc'),
                         'n_trials': payload.get('n_trials')}
        for k, row in payload['folds'].items():
            key = int(k)
            if key in folds:
                raise SystemExit('fold %d appears in more than one shard (%s)'
                                 % (key, path.name))
            folds[key] = row
        tag = path.name.split('__shard-', 1)[1][:-len('.json')]
        val_shard = PREDICTIONS_DIR / ('val_%s_%s_s%d__shard-%s.npz'
                                       % (model, modality, seed, tag))
        if not val_shard.is_file():
            raise SystemExit('shard report %s is missing its val npz %s'
                             % (path.name, val_shard.name))
        with np.load(val_shard) as data:
            shard_folds = set(int(k) for k in payload['folds'])
            if 'fold' in data.files:
                seen_folds = set(int(x) for x in np.unique(data['fold']))
                if seen_folds != shard_folds:
                    raise SystemExit('val shard %s folds %s do not match its '
                                     'report folds %s'
                                     % (val_shard.name, sorted(seen_folds),
                                        sorted(shard_folds)))
            elif not str(model).startswith('gat'):
                raise SystemExit('val shard %s is missing fold tags'
                                 % val_shard.name)
        log.info('merged shard %s (%d fold(s))', path.name,
                 len(payload['folds']))

    results = [dict(row, k=k) for k, row in sorted(folds.items())]
    expected = sorted(f.number for f in
                      build_plan(load_patient_outcomes(), n_splits=n_folds).folds)
    missing = [k for k in expected if k not in folds]
    if missing:
        raise SystemExit('shards incomplete: missing fold(s) %s'
                         % ', '.join(str(k) for k in missing))

    report = _save_cv_report(model, modality, seed, results,
                             selection=selection)
    log.info('cv report merged: %s, %d folds, mean AUC %.4f',
             model, report['n_folds'], report['mean_auc'] or float('nan'))

    parts = []
    fold_per_row = []
    seen = set()
    for path in _shard_val_npz_paths(model, modality, seed):
        with np.load(path) as data:
            pids = data['patient_id']
            fold_nums = (data['fold'].astype(int).copy()
                         if 'fold' in data.files
                         else np.full(len(pids), 0, dtype=np.int64))
            overlap = seen & set(pids.tolist())
            if overlap:
                raise SystemExit('val predictions duplicated across shards: %s'
                                 % ', '.join(sorted(overlap)[:5]))
            seen |= set(pids.tolist())
            parts.append((pids, data['outcome'], data['prob']))
            fold_per_row.append(fold_nums)
    folds_flat = (None if not fold_per_row or
                  any((row == 0).all() for row in fold_per_row)
                  else np.concatenate(fold_per_row))
    _save_val_preds(model, modality, seed, parts, folds=folds_flat)
    return report



def run_ablation(args, plan, sub, store):
    log.info('=== ablation: HPO reference on eeg_ecg, singles share configs ===')
    ref = run_gat_modality('eeg_ecg', args, plan, sub, store)
    shared = {r['k']: r['best_params'] for r in ref}
    for modality in ('eeg', 'ecg'):
        leg_args = args
        if modality == 'ecg' and getattr(args, 'delta_features', False):
            log.info('ablation/ecg: --delta-features dropped for the ecg '
                     'leg (delta is definitionally empty on ECG-only nodes)')
            leg_args = copy.copy(args)
            leg_args.delta_features = False
        run_gat_modality(modality, leg_args, plan, sub, store, shared=shared)



def _resolve_cv_selection(args, plan, nfm, graphs, te_mean_k=None):
    cached = getattr(args, '_cv_selection', None)
    if cached and cached.get('best_params'):
        return cached
    model = effective_model('gat', getattr(args, 'n_folds', 10))
    path = REPORTS_DIR / ('cv_%s_%s_s%d.json'
                          % (model, args.modality, args.seed))
    if path.exists():
        payload = json.loads(path.read_text(encoding='utf-8'))
        params = payload.get('best_params')
        if not params:
            first = next(iter(payload.get('folds', {}).values()), None)
            params = first.get('best_params') if first else None
        if params:
            return {'rule': payload.get('selection', 'cross_fold_mean'),
                    'best_params': params,
                    'mean_auc': payload.get('selection_mean_auc'),
                    'std_auc': payload.get('selection_std_auc'),
                    'n_trials': payload.get('n_trials')}
    return _cv_search_selection(args, plan, nfm, graphs,
                                te_mean_k=te_mean_k, folds=None)


def run_topology_controls(args, plan, sub, store):
    from graph.per_patient_graphs import (build_patient_graph, full_graph,
                                          random_graph)
    from train import build_gat_data_list
    args.modality = args.modality
    nfm = _build_nfm(sub, args.modality, args)
    graphs = build_fold_graphs(store, plan, DEFAULT_TOPOLOGY, args.modality)
    te_mean_k = (sliced_te_means(store, plan, args.modality)
                 if getattr(args, 'topology_hpo', False) else None)
    selection = _resolve_cv_selection(args, plan, nfm, graphs,
                                      te_mean_k=te_mean_k)
    model_kwargs, cfg = config_from_params(selection['best_params'])

    pids = np.unique(nfm.patient_ids)
    first = build_patient_graph(store, pids[0], DEFAULT_TOPOLOGY, args.modality)
    per_patient = build_gat_data_list(nfm, *first)
    for pid in pids:
        ei, ew = build_patient_graph(store, pid, DEFAULT_TOPOLOGY, args.modality)
        ew = np.asarray(ew, dtype=np.float32)
        peak = float(ew.max()) if ew.size else 0.0
        if peak > 0:
            ew = ew / peak
        ei_t = torch.as_tensor(ei, dtype=torch.long)
        ew_t = torch.as_tensor(ew, dtype=torch.float32)
        for i in np.flatnonzero(nfm.patient_ids == pid):
            per_patient[int(i)].edge_index = ei_t
            per_patient[int(i)].edge_weight = ew_t
    data_lists = {
        'per_patient_te': per_patient,
        'random_graph': build_gat_data_list(
            nfm, *random_graph(int(args.seed), n_nodes=int(nfm.n_nodes))),
        'fully_connected': build_gat_data_list(
            nfm, *full_graph(n_nodes=int(nfm.n_nodes))),
    }

    fold_ids = _select_folds(plan, args.folds)
    topologies = {}
    for name, data_list in data_lists.items():
        fold_aucs = {}
        for k in fold_ids:
            fold = _fold_by_number(plan, k)
            fold_cfg = dict(cfg)
            fold_cfg['sampler_seed'] = int(args.seed) + 1000 * int(k)
            model = _build_gat(model_kwargs, args, nfm=nfm)
            res = fit(model, nfm, fold, None, None, config=fold_cfg,
                      device=args.device, data_list=data_list,
                      history_path=REPORTS_DIR / ('topology_%s_fold%d_history_s%d.json'
                                                  % (name, k, args.seed)))
            fold_aucs[str(k)] = float(res.metrics.get('auc'))
            log.info('#10 %s fold %d val AUC %.4f', name, k,
                     fold_aucs[str(k)])
        aucs = [a for a in fold_aucs.values() if np.isfinite(a)]
        topologies[name] = {
            'mean_auc': float(np.mean(aucs)) if aucs else None,
            'std_auc': float(np.std(aucs)) if aucs else None,
            'fold_aucs': fold_aucs,
        }
    payload = {'model': 'gat_topology_controls', 'modality': args.modality,
               'seed': int(args.seed), 'n_folds': len(fold_ids),
               'best_params': selection['best_params'],
               'selection': selection['rule'],
               'n_trials': selection.get('n_trials'),
               'topologies': topologies}
    ensure_dirs()
    save_json(REPORTS_DIR / ('per_patient_graph_s%d.json' % args.seed), payload)
    log.info('#10 topology controls written: per_patient_graph_s%d.json '
             '(%s)', args.seed,
             ', '.join('%s %.4f' % (k, v['mean_auc'] or float('nan'))
                       for k, v in topologies.items()))
    return payload


def run_repeated_cv(args, plan, sub, store):
    import repeated_cv
    from graph.fold_graphs import node_indices
    md = load_patient_outcomes()
    rep = repeated_cv.build_repeated_plan(
        md['patient_id'], md['outcome_label'], n_repeats=5, n_splits=5,
        seed=int(args.seed))
    nfm = _build_nfm(sub, args.modality, args)
    graphs = build_fold_graphs(store, plan, DEFAULT_TOPOLOGY, args.modality)
    te_mean_k = (sliced_te_means(store, plan, args.modality)
                 if getattr(args, 'topology_hpo', False) else None)
    selection = _resolve_cv_selection(args, plan, nfm, graphs,
                                      te_mean_k=te_mean_k)
    model_kwargs, cfg = config_from_params(selection['best_params'])
    if getattr(args, 'ls', False):
        cfg['label_smoothing'] = 0.1
    idx = node_indices(args.modality)
    n_nodes = len(idx)
    fold_aucs = []
    for n, fold in enumerate(rep.folds):
        te = store.aggregate(fold.train.tolist())[np.ix_(idx, idx)]
        ei, ew = graph_for(te, DEFAULT_TOPOLOGY, n_nodes)
        fold_cfg = dict(cfg)
        fold_cfg['sampler_seed'] = int(args.seed) + 1000 * n
        model = _build_gat(model_kwargs, args, nfm=nfm)
        res = fit(model, nfm, fold, ei, ew, config=fold_cfg,
                  device=args.device,
                  history_path=REPORTS_DIR / ('repeated_cv_fold%d_history_s%d.json'
                                              % (n, args.seed)))
        fold_aucs.append(float(res.metrics.get('auc')))
        log.info('#23 repeat %d fold %d val AUC %.4f', fold.repeat,
                 fold.number, fold_aucs[-1])
    agg = repeated_cv.aggregate_auc(rep, fold_aucs)
    payload = {
        'model': 'gat', 'modality': args.modality, 'seed': int(args.seed),
        'n_repeats': rep.n_repeats, 'n_splits': rep.n_splits,
        'n_folds': agg['n_folds'],
        'n_patients': int(len(rep.patients)),
        'mean_auc': agg['mean_auc'],
        'sd_across_repeats': agg['sd_across_repeats'],
        'sd_across_folds': agg['sd_across_folds'],
        'repeat_means': agg['repeat_means'],
        'fold_aucs': fold_aucs,
        'best_params': selection['best_params'],
        'selection': selection['rule'],
        'n_trials': selection.get('n_trials'),
        'reporting': ('additional stability result reported alongside the '
                      'isolated 80/20 holdout; never a replacement'),
    }
    ensure_dirs()
    save_json(REPORTS_DIR / ('repeated_cv_s%d.json' % args.seed), payload)
    log.info('#23 repeated CV written: repeated_cv_s%d.json mean AUC %.4f '
             '(SD repeats %.4f, folds %.4f)', args.seed,
             payload['mean_auc'], payload['sd_across_repeats'],
             payload['sd_across_folds'])
    return payload


def run_tuned_rf(args):
    import rf_tuned
    from models import rf_tuning
    trials = (rf_tuning.N_TRIALS if getattr(args, 'rf_trials', None) is None
              else int(args.rf_trials))
    out = HPO_DIR / ('rf_tuned_s%d.json' % args.seed)
    return rf_tuned.run(n_trials=trials,
                        folds=rf_tuned.parse_folds(args.folds),
                        seed=int(args.seed), out_path=out)



def _parse_args(argv):
    ap = argparse.ArgumentParser(
        description='End-to-end modelling runner (Step 6)')
    ap.add_argument('--model', default='gat', choices=('gat', 'rf', 'resnet'))
    ap.add_argument('--modality', default='eeg_ecg', choices=MODALITIES)
    ap.add_argument('--ablation', action='store_true',
                    help='GAT over eeg/ecg/eeg_ecg (eeg_ecg HPO, singles share)')
    ap.add_argument('--smoke', action='store_true',
                    help='balanced 40-patient mini-plan, soft preflight')
    ap.add_argument('--limit', type=int, default=0,
                    help='smoke: balanced mini-plan over N patients (>=20)')
    ap.add_argument('--search', default=DEFAULT_SEARCH, choices=SEARCHES,
                    help='HPO backend per fold (default %s)' % DEFAULT_SEARCH)
    ap.add_argument('--max-combos', type=int, default=0,
                    help='grid backend: max NEW combos per fold per '
                         'invocation (0 = all remaining)')
    ap.add_argument('--trials', type=int, default=50,
                    help='Optuna backend only: NEW trials for the ONE '
                         'cross-fold study (GAT track); 0 = add none and '
                         'reuse it. Ignored by --search grid, where '
                         '--max-combos governs')
    ap.add_argument('--folds', default=None,
                    help='fold range, e.g. "1-3". With --search optuna a '
                         'partial run must reuse the full-plan study '
                         '(--trials 0): the single study always scores the '
                         'whole plan, so --folds plus new trials is refused')
    ap.add_argument('--refit-workers', type=int, default=3,
                    help='parallel GAT refit workers (default: 3)')
    ap.add_argument('--jobs', type=int, default=8,
                    help='TE precompute workers (only when the cache is cold)')
    ap.add_argument('--device', default='auto', choices=('auto', 'cpu', 'cuda'))
    ap.add_argument('--mask-concat', action='store_true',
                    help='ResNet: concatenate the missing mask as extra channels')
    ap.add_argument('--epochs', type=int, default=0,
                    help='override ResNet max epochs (default 100; smoke helper)')
    ap.add_argument('--no-final', action='store_true',
                    help='skip the final CV-pool refit + holdout predictions')
    ap.add_argument('--topology-controls', action='store_true',
                    help='#10: run the per-patient-TE, random and fully-'
                         'connected GAT topologies side by side; writes '
                         'reports/per_patient_graph_s<seed>.json')
    ap.add_argument('--repeated-cv', action='store_true',
                    help='#23: 5x5 repeated stratified CV over all scored '
                         'patients (stability result, not a holdout '
                         'replacement); writes reports/repeated_cv_s<seed>.json')
    ap.add_argument('--tuned-rf', action='store_true',
                    help='#11: also run the matched-budget tuned Random '
                         'Forest; writes results/hpo/rf_tuned_s<seed>.json '
                         'beside the untouched untuned baseline')
    ap.add_argument('--rf-trials', type=int, default=None,
                    help='tuned RF Optuna trials (default %d, the GAT CV '
                         'budget)' % CV_TRIALS_DEFAULT)
    ap.add_argument('--plan-only', action='store_true',
                    help='build and validate the plan/flags, then exit '
                         'without training (dry wiring check)')
    ap.add_argument('--merge-shards', action='store_true',
                    help='only merge per-fold shard results written by '
                         'parallel --folds sessions, then exit')
    ap.add_argument('--final-only', action='store_true',
                    help='ResNet: skip CV folds and only run the final '
                         'pool refit + holdout scoring (after merge-shards)')
    ap.add_argument('--late-window', action='store_true',
                    help='append 24-48h late-window windows (ICARE_*_late.npz) '
                         'to each patient\'s clip stack (opt-in)')
    ap.add_argument('--edge-feature', action='store_true',
                    help='GAT: pass the normalised TE magnitude as an '
                         'attention-bias edge feature (opt-in; stored '
                         'configs without the key stay unweighted)')
    ap.add_argument('--topology-hpo', action='store_true',
                    help='GAT HPO sweeps the graph shape too (topo_mode '
                         'topk, topo_k {3,5,8,10,15}, topo_directed); '
                         'optuna-only; refits rebuild the winning topology')
    ap.add_argument('--sym-edges', dest='sym_edges', action='store_true',
                    help='strict (A + A^T)/2 graph symmetrisation of the '
                         'TE fold graphs (one-sided pairs halved + reversed '
                         'edge added); no HPO change')
    ap.add_argument('--focal', action='store_true',
                    help='focal loss gamma=2 on the clip BCE (Lin et al. '
                         '2017) + pos_weight=2 (Poor prior weighting); '
                         'no HPO change')
    ap.add_argument('--dropedge', action='store_true',
                    help='DropEdge p=0.15 on the train graph per epoch '
                         '(Rong et al. 2020); no HPO change')
    ap.add_argument('--ls', action='store_true',
                    help='clip BCE label smoothing alpha=0.1 on the refits '
                         '(Szegedy et al. 2016); no HPO change')
    ap.add_argument('--swa', action='store_true',
                    help='refit reads out the SWA state (mean of the last '
                         '10 plateau states) when it beats the best-val '
                         'state (Izmailov et al. 2018, Stochastic Weight '
                         'Averaging)')
    ap.add_argument('--long-epochs', action='store_true',
                    help='refit winners with max_epochs raised to 400 '
                         '(Table 3.2 HPO cap stays 200; no salt change)')
    ap.add_argument('--mil', action='store_true',
                    help='GAT: patient-level attention MIL readout (Ilse '
                         '2018); trains on Bags, tags artifacts _mil; '
                         'compatible with --late-window / --n-folds; no '
                         'HPO) (opt-in)')
    ap.add_argument('--pos-weight-hpo', action='store_true',
                    help='HPO explores the positive-class BCE weight '
                         '(pos_weight in {1, 2, 3}); study salt _pw. '
                         'Optuna-only (dynamic pool).')
    ap.add_argument('--mlp-control', action='store_true',
                    help='GAT ablation WITHOUT a graph: self-loops only '
                         '(per-node MLP); artifacts tagged mlpctl')
    ap.add_argument('--delta-features', action='store_true',
                    help='append per-patient late-minus-early relative '
                         'band power per EEG node (node dims 4 -> 8, '
                         '2F -> 16; requires --late-window)')
    ap.add_argument('--seed', type=int, default=SEED)
    ap.add_argument('--n-folds', type=int, default=10,
                    help='CV fold count for the full-plan GAT track: 10 is the '
                         'canonical thesis plan (default). A non-default value '
                         '(iteration-only, e.g. 8) reroutes GAT artifacts to '
                         'the gat_f8 namespace; baselines and canonical files '
                         'are untouched. Ignored by --smoke.')
    return ap.parse_args(argv)


def main(argv=None):
    args = _parse_args(argv)
    logging.basicConfig(level=logging.INFO, format='%(message)s')
    set_seed(args.seed)
    ensure_dirs()

    if args.merge_shards and args.final_only:
        raise SystemExit('--merge-shards and --final-only cannot be combined')
    if args.final_only:
        if args.model != 'resnet' or args.ablation:
            raise SystemExit('--final-only is only supported for resnet')
        if args.folds:
            raise SystemExit('--final-only cannot be combined with --folds')
        if args.no_final:
            raise SystemExit('--final-only cannot be combined with --no-final')
    if args.merge_shards:
        merge_gat_shards(args.modality, args.seed, n_folds=args.n_folds,
                         model=args.model)
        return 0

    if args.ablation:
        args.model = 'gat'
    args.device = _resolve_device(None if args.device == 'auto' else args.device)
    log.info('device: %s', args.device)

    md = load_patient_outcomes()
    smoke = args.smoke or args.limit >= 20
    if smoke:
        limit = args.limit if args.limit >= 20 else 40
        half = limit // 2
        good = md[md['outcome_label'] == 0].iloc[:half]
        poor = md[md['outcome_label'] == 1].iloc[:half]
        plan = build_plan(pd.concat([good, poor]), n_splits=3)
        if args.n_folds != 10:
            raise SystemExit('--n-folds applies to full-plan iteration runs '
                             'only; drop --smoke/--limit or use the default')
        log.info('smoke plan: %d balanced patients (%d folds + holdout)',
                 len(plan_patients(plan)), len(plan.folds))
    else:
        plan = build_plan(md, n_splits=args.n_folds)
        log.info('full plan: holdout %d + pool %d (%d folds)%s',
                 len(plan.test_patients), len(plan.cv_pool_patients),
                 len(plan.folds),
                 '' if args.n_folds == 10 else
                 ' [iteration geometry; GAT artifacts in gat_f8 namespace]')

    sub = pl.load_features(strict=not smoke,
                           reference_patients=plan.cv_pool_patients)
    sub = sub[sub['Patient_ID'].isin(plan_patients(plan))]

    if args.plan_only:
        log.info('plan-only: %d patients, %d folds; switches resolved: '
                 'topology_controls=%s repeated_cv=%s tuned_rf=%s '
                 'cross_fold_hpo=%s', len(plan_patients(plan)), len(plan.folds),
                 args.topology_controls, args.repeated_cv, args.tuned_rf,
                 args.search == 'optuna')
        return 0

    needs_te = (args.ablation or args.model == 'gat' or args.topology_controls
                or args.repeated_cv)
    store = None
    if needs_te:
        store = precompute_plan_te(plan, jobs=args.jobs)

    if args.ablation:
        run_ablation(args, plan, sub, store)
    elif args.model == 'rf':
        run_rf_modality(args.modality, args, plan, sub, store)
    elif args.model == 'resnet':
        run_resnet_modality(args.modality, args, plan, sub, store)
    else:
        run_gat_modality(args.modality, args, plan, sub, store)
    if args.topology_controls:
        run_topology_controls(args, plan, sub, store)
    if args.repeated_cv:
        run_repeated_cv(args, plan, sub, store)
    if args.tuned_rf:
        run_tuned_rf(args)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())