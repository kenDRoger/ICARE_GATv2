import argparse
import json
import logging
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.stats as st
import torch
from sklearn.metrics import roc_auc_score

from cv import build_plan, load_patient_outcomes
from features.node_features import (
    ECG_NODE_INDEX,
    MODALITIES,
    build_node_features,
)
from features.parquet_loader import load_features, load_validity
from graph.fold_graphs import (
    DEFAULT_TOPOLOGY,
    aggregate_holdout_te,
    graph_for,
    node_indices,
    plan_patients,
)
from graph.transfer_entropy import DEFAULT_TE_PARAMS, TransferEntropyStore
import evaluate
import hpo
from models.gat import GATv2Model
from paths import (
    CONNECTIVITY_DIR,
    METADATA_FILE,
    MODELS_DIR,
    PLOTS_DIR,
    PREDICTIONS_DIR,
    PROCESSED_DIR,
    REPORTS_DIR,
)
from train import _resolve_device
from utils import save_json, set_seed

log = logging.getLogger('interpret')

SEED = 42
MODEL = 'gat'



def json_load(path):
    with open(path, 'r', encoding='utf-8') as fh:
        return json.load(fh)


def config_from_params(params):
    model_kwargs = {
        'in_channels': hpo.MODEL_IN_CHANNELS,
        'hidden': params['hidden'],
        'n_layers': params['n_layers'],
        'n_heads': params['n_heads'],
        'dropout': params['dropout'],
    }
    train_config = {
        'batch_size': params['batch_size'],
        'max_epochs': params['max_epochs'],
        'lr': params['lr'],
        'weight_decay': params['weight_decay'],
        'artificial_mask_prob': params.get('artificial_mask_prob', 0.0),
    }
    return model_kwargs, train_config


def model_kwargs_default(key):
    kw, _ = config_from_params({})
    return kw.get(key)

def load_final_model(modality, seed=SEED, models_dir=MODELS_DIR,
                     reports_dir=REPORTS_DIR):
    cv_path = reports_dir / f'cv_{MODEL}_{modality}_s{seed}.json'
    cv = json_load(cv_path)
    items = [(k, v) for k, v in cv['folds'].items()
             if np.isfinite(v.get('auc', float('nan')))]
    if not items:
        raise ValueError("no finite-AUC fold in %s" % cv_path)
    key, best = max(items, key=lambda kv: kv[1]['auc'])
    model_kwargs, _ = config_from_params(best['best_params'])
    path = models_dir / f'{MODEL}_{modality}_final_s{seed}.pt'
    state = torch.load(str(path), map_location='cpu')
    if isinstance(state, dict) and 'state_dict' in state:
        state = state['state_dict']
    first_out, trained_in = state['convs.0.lin_l.weight'].shape
    heads = model_kwargs['n_heads']
    model_kwargs['in_channels'] = int(trained_in)
    if heads and first_out % heads == 0:
        model_kwargs['hidden'] = int(first_out // heads)
    edge_feature = 'convs.0.lin_edge.weight' in state
    model_kwargs['edge_feature'] = bool(edge_feature)
    model = GATv2Model(**model_kwargs)
    model.load_state_dict(state)
    model.eval()
    meta = {
        'best_fold': key,
        'best_params': best['best_params'],
        'best_epoch': int(best['best_epoch']),
        'best_auc': float(best['auc']),
        'model_file': str(path),
        'in_channels': int(trained_in),
        'edge_feature': bool(edge_feature),
    }
    return model, meta


def train_demo_gat(nfm, plan, edge_index, edge_weight, device, seed=SEED):
    import train
    from cv import Fold
    model = GATv2Model(in_channels=int(nfm.n_features_per_node), hidden=8,
                       n_layers=1, n_heads=2, dropout=0.1)
    fold = Fold(number=-1,
                train=np.asarray(plan.cv_pool_patients, dtype=str),
                val=np.asarray(plan.test_patients, dtype=str))
    config = {'batch_size': 16, 'lr': 1e-3, 'weight_decay': 1e-4,
              'artificial_mask_prob': 0.0, 'max_epochs': 20, 'patience': 5,
              'sampler_seed': int(seed), 'num_workers': 0}
    log.info('training a smoke GAT: %d pool patients -> %d test patients',
             len(plan.cv_pool_patients), len(plan.test_patients))
    res = train.fit(model, nfm, fold, edge_index, edge_weight, config, device)
    model.load_state_dict(res.best_state)
    model.eval()
    meta = {
        'best_fold': 'demo', 'best_params': {},
        'best_epoch': int(res.best_epoch),
        'best_auc': float(res.metrics.get('auc')) if res.metrics else None,
        'model_file': '<smoke demo — trained inside interpret>',
        'in_channels': int(nfm.n_features_per_node),
        'trained_in_interpret': True,
    }
    return model, meta


def holdout_graph(plan, modality='eeg_ecg', topology=None, te_params=None,
                  jobs=8):
    store = TransferEntropyStore(params=te_params or DEFAULT_TE_PARAMS)
    store.precompute(plan_patients(plan), jobs=jobs)
    idx = node_indices(modality)
    n_nodes = int(idx.size)
    te = aggregate_holdout_te(store, plan, cache=True)[np.ix_(idx, idx)]
    return graph_for(te, topology or DEFAULT_TOPOLOGY, n_nodes)


def make_plan(md, smoke=False, limit=40, seed=SEED):
    if smoke:
        n = max(int(limit), 20)
        half = n // 2
        good = md[md['outcome_label'] == 0].iloc[:half]
        poor = md[md['outcome_label'] == 1].iloc[:half]
        plan = build_plan(pd.concat([good, poor]), n_splits=3, seed=seed)
        log.info('smoke plan: %d balanced patients (%d folds + holdout)',
                 len(plan_patients(plan)), len(plan.folds))
    else:
        plan = build_plan(md, seed=seed)
        log.info('full plan: holdout %d + pool %d (%d folds)',
                 len(plan.test_patients), len(plan.cv_pool_patients),
                 len(plan.folds))
    return plan


def normalise_edges(edge_weight):
    ew = np.asarray(edge_weight, dtype=np.float32)
    m = float(ew.max()) if ew.size else 1.0
    return ew / m if m > 0 else ew



def _clip_attention(model, x, edge_index, edge_weight, device):
    xi = torch.as_tensor(np.asarray(x, dtype=np.float32), device=device)
    ei = torch.as_tensor(np.asarray(edge_index, dtype=np.int64), device=device)
    ew = torch.as_tensor(np.asarray(edge_weight, dtype=np.float32), device=device)
    with torch.no_grad():
        prob, (_, alpha) = model(xi, ei, ew, return_attention=True)
    att = alpha.mean(dim=1).cpu().numpy()
    return float(prob.reshape(()).cpu().numpy()), att


def _scatter_attention(edge_index, att, n_nodes):
    A = np.zeros((n_nodes, n_nodes), dtype=np.float64)
    np.add.at(A, (edge_index[0], edge_index[1]), att)
    return A


def patient_attention(model, nfm, pid, edge_index, edge_weight, device):
    idx = np.flatnonzero(nfm.patient_ids == pid)
    x_all = nfm.node_features()
    n_nodes = int(edge_index.max()) + 1
    A = np.zeros((n_nodes, n_nodes), dtype=np.float64)
    clip_probs = []
    for i in idx:
        prob, att = _clip_attention(model, x_all[i], edge_index, edge_weight, device)
        A += _scatter_attention(edge_index, att, n_nodes)
        clip_probs.append(prob)
    return A / max(len(clip_probs), 1), float(np.mean(clip_probs))


def attention_heatmaps(model, nfm, patient_ids, edge_index, edge_weight, device):
    return {pid: dict(zip(
        ('A', 'prob'),
        patient_attention(model, nfm, pid, edge_index, edge_weight, device)))
        for pid in patient_ids}



def _hub_edge_family(n, hub):
    family = []
    for i in range(n):
        if i == hub:
            continue
        family.append((i, hub, 'to_hub'))
        family.append((hub, i, 'from_hub'))
    return sorted(family, key=lambda t: (t[0], t[1]))


def group_heatmaps(maps, labels, pid_list, hub_node=None):
    pid_list = list(pid_list)
    good, poor = [], []
    for pid in pid_list:
        (good if int(labels[pid]) == 0 else poor).append(maps[pid]['A'])
    good = np.asarray(good)
    poor = np.asarray(poor)
    shape = maps[pid_list[0]]['A'].shape
    good_mean = good.mean(axis=0) if good.size else np.zeros(shape)
    poor_mean = poor.mean(axis=0) if poor.size else np.zeros(shape)
    n = int(shape[0])
    hub = n - 1 if hub_node is None else hub_node

    edges = []
    for src, dst, role in _hub_edge_family(n, hub):
        g_vals = np.asarray([maps[p]['A'][src, dst] for p in pid_list
                            if int(labels[p]) == 0])
        p_vals = np.asarray([maps[p]['A'][src, dst] for p in pid_list
                            if int(labels[p]) == 1])
        record = {
            'src': int(src), 'dst': int(dst), 'role': role,
            'good_mean': float(g_vals.mean()) if g_vals.size else None,
            'poor_mean': float(p_vals.mean()) if p_vals.size else None,
            'n_good': int(g_vals.size), 'n_poor': int(p_vals.size),
        }
        if g_vals.size > 1 and p_vals.size > 1:
            u = st.mannwhitneyu(g_vals, p_vals, alternative='two-sided')
            record['u_statistic'] = float(u.statistic)
            record['p'] = float(u.pvalue)
        else:
            record['p'] = None
        edges.append(record)

    fam = [e for e in edges if e['p'] is not None and np.isfinite(e['p'])]
    if fam:
        order = np.argsort([e['p'] for e in fam])
        m = len(fam)
        holm = [None] * m
        prev = 0.0
        for rank, i in enumerate(order):
            holm[i] = min(1.0, max(float(fam[i]['p']) * (m - rank), prev))
            prev = holm[i]
        for e, h in zip(fam, holm):
            e['p_holm'] = h
    for e in edges:
        if 'p_holm' not in e:
            e['p_holm'] = None

    return {
        'n_patients': len(pid_list),
        'n_good': int(good.shape[0]), 'n_poor': int(poor.shape[0]),
        'n_nodes': n, 'hub_node': int(hub),
        'good_mean': good_mean.tolist(),
        'poor_mean': poor_mean.tolist(),
        'diff_poor_minus_good': (poor_mean - good_mean).tolist(),
        'edge_family': edges,
    }



def _auc(labels, probs):
    labels = np.asarray(labels, dtype=int)
    probs = np.asarray(probs, dtype=np.float64)
    return float('nan') if len(np.unique(labels)) < 2 \
        else float(roc_auc_score(labels, probs))


def ablation_fidelity(model, nfm, pid_list, labels, maps, edge_index,
                      edge_weight, device, k_grid=(2, 4, 6, 8, 10, 15, 20),
                      n_random=10, seed=SEED):
    pid_list = list(pid_list)
    y = np.asarray([int(labels[p]) for p in pid_list])
    E = int(edge_index.shape[1])
    ks = sorted(k for k in k_grid if 0 < k < E)
    if not ks:
        raise ValueError("no k in k_grid is 0<k<%d (edges): %s" % (E, k_grid))

    rng = np.random.default_rng(seed)
    if not edge_index.shape == (2, E) or edge_index.size == 0:
        raise ValueError("edge_index must be (2, E) with E > 0")
    waterfall = np.asarray(edge_index, dtype=np.int64)
    weights = normalise_edges(edge_weight)

    intact = np.asarray([maps[p]['prob'] for p in pid_list])
    auc_intact = _auc(y, intact)

    def _score_subset(keep, pid):
        return _patient_prob(model, nfm, pid, waterfall[:, keep], weights[keep],
                             device)

    per_budget = []
    patient_deltas = {}
    for k in ks:
        top_probs = np.empty(len(pid_list))
        rand_probs = np.empty(len(pid_list))
        for i, pid in enumerate(pid_list):
            scores = maps[pid]['A'][waterfall[0], waterfall[1]]
            top_k = np.argsort(scores)[::-1][:k]
            keep = np.ones(E, dtype=bool)
            keep[top_k] = False
            top_probs[i] = _score_subset(keep, pid)

            r_vals = np.empty(n_random)
            for r in range(n_random):
                keep = np.ones(E, dtype=bool)
                keep[rng.choice(E, size=k, replace=False)] = False
                r_vals[r] = _score_subset(keep, pid)
            rand_probs[i] = r_vals.mean()

        auc_top = _auc(y, top_probs)
        auc_rand = _auc(y, rand_probs)
        per_budget.append({
            'k': int(k),
            'auc_top': auc_top,
            'auc_rand_mean': auc_rand,
            'delta_auc_top': auc_intact - auc_top,
            'delta_auc_rand': auc_intact - auc_rand,
        })
        patient_deltas[k] = (np.abs(intact - top_probs),
                             np.abs(intact - rand_probs))

    delta_top_grid = np.asarray([b['delta_auc_top'] for b in per_budget])
    delta_rand_grid = np.asarray([b['delta_auc_rand'] for b in per_budget])
    wilcoxon_budget = {}
    if len(per_budget) >= 2:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)
            res = st.wilcoxon(delta_top_grid, delta_rand_grid,
                              alternative='two-sided')
        wilcoxon_budget = {'statistic': float(res.statistic),
                           'p_value': float(res.pvalue),
                           'n': int(len(per_budget))}
        wilcoxon_budget['degenerate'] = bool(
            np.all(np.isnan(res.statistic)))

    k_ref = per_budget[len(per_budget) // 2]['k']
    d_top, d_rand = patient_deltas[k_ref]
    wilcoxon_patient = {}
    if np.any(d_top != d_rand):
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)
            res = st.wilcoxon(d_top, d_rand, alternative='two-sided')
        wilcoxon_patient = {'statistic': float(res.statistic),
                            'p_value': float(res.pvalue),
                            'n_patients': int(len(d_top))}
        wilcoxon_patient['degenerate'] = bool(
            np.all(np.isnan(res.statistic)))

    return {
        'auc_intact': auc_intact,
        'n_edges': E,
        'per_budget': per_budget,
        'wilcoxon_budget': wilcoxon_budget,
        'k_ref': int(k_ref),
        'wilcoxon_patient': wilcoxon_patient,
    }


def _patient_prob(model, nfm, pid, edge_index, edge_weight, device):
    idx = np.flatnonzero(nfm.patient_ids == pid)
    x_all = nfm.node_features()
    probs = [_clip_attention(model, x_all[i], edge_index, edge_weight, device)[0]
             for i in idx]
    return float(np.mean(probs))



def _mpl():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    return plt


def channel_names(pid, processed_dir=PROCESSED_DIR):
    pid4 = str(int(pid)).zfill(4)
    with np.load(processed_dir / ('ICARE_%s.npz' % pid4)) as z:
        return list(z['channel_names'])


def plot_roc_overlay(predictions_dir, out, seed=SEED):
    from sklearn.metrics import auc, roc_curve
    plt = _mpl()
    fig, ax = plt.subplots(figsize=(5.6, 5))
    plotted = False
    for model, modality, run_seed in evaluate.available_runs(predictions_dir):
        if run_seed != seed:
            continue
        try:
            (_, _, _), (_, t_y, t_p), _, _, _ = evaluate._load_pair(
                model, modality, run_seed, predictions_dir)
        except (FileNotFoundError, KeyError):
            continue
        fpr, tpr, _ = roc_curve(t_y, t_p)
        ax.plot(fpr, tpr, lw=1.6,
                label='%s/%s  AUC=%.3f' % (model, modality, auc(fpr, tpr)))
        plotted = True
    if not plotted:
        raise ValueError('no s%d holdout runs found in %s'
                         % (seed, predictions_dir))
    ax.plot([0, 1], [0, 1], 'k--', lw=0.8)
    ax.set_xlabel('False positive rate')
    ax.set_ylabel('True positive rate')
    ax.legend(loc='lower right', fontsize=8)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=300, bbox_inches='tight')
    plt.close(fig)


def plot_confusion(y_true, y_prob, threshold, out):
    from sklearn.metrics import confusion_matrix
    plt = _mpl()
    pred = (np.asarray(y_prob) > threshold).astype(int)
    cm = confusion_matrix(y_true, pred)
    fig, ax = plt.subplots(figsize=(4.2, 3.6))
    ax.imshow(cm, cmap='Blues')
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, '%d' % cm[i, j], ha='center', va='center',
                    fontsize=13)
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(['Pred Good', 'Pred Poor'])
    ax.set_yticklabels(['True Good', 'True Poor'])
    ax.set_title('threshold = %.3f' % threshold)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out, dpi=300, bbox_inches='tight')
    plt.close(fig)


def plot_heatmap(matrix, title, out, names=None, vmin=None, vmax=None):
    plt = _mpl()
    A = np.asarray(matrix, dtype=float)
    fig, ax = plt.subplots(figsize=(6.2, 5.4))
    im = ax.imshow(A, cmap='viridis', vmin=vmin, vmax=vmax)
    fig.colorbar(im, ax=ax, fraction=0.046)
    n = A.shape[0]
    if names and len(names) == n:
        ax.set_xticks(range(n))
        ax.set_yticks(range(n))
        ax.set_xticklabels(names, rotation=90, fontsize=6)
        ax.set_yticklabels(names, fontsize=6)
    ax.set_title(title)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out, dpi=300, bbox_inches='tight')
    plt.close(fig)


def plot_cross_modal(edge_family, out, names=None):
    plt = _mpl()
    rows = [e for e in edge_family if e['role'] == 'to_hub']
    rows.sort(key=lambda e: e['src'])
    labels = [(names[e['src']] if names and e['src'] < len(names)
               else 'Ch%d' % e['src']) for e in rows]
    diffs = [((e['poor_mean'] or 0.0) - (e['good_mean'] or 0.0)) for e in rows]
    sig = ['*' if (e['p'] is not None and e['p'] < 0.05) else ''
           for e in rows]
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    bars = ax.bar(labels, diffs, width=0.6)
    for b, s in zip(bars, sig):
        b.set_alpha(0.85)
        if s:
            ax.text(b.get_x() + b.get_width() / 2,
                    b.get_height() + (0.004 if b.get_height() >= 0 else -0.011),
                    s, ha='center', fontsize=12, color='darkred')
    ax.axhline(0.0, color='k', lw=0.6)
    ax.set_ylabel('mean attention Poor - Good')
    ax.set_title('EEG -> ECG hub attention (top-k edges), * p<0.05 Mann-Whitney')
    ax.tick_params(axis='x', rotation=90, labelsize=7)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out, dpi=300, bbox_inches='tight')
    plt.close(fig)


def plot_ablation(fidelity, out):
    plt = _mpl()
    per = fidelity['per_budget']
    ks = [b['k'] for b in per]
    fig, ax = plt.subplots(figsize=(5.2, 4))
    ax.plot(ks, [b['delta_auc_top'] for b in per], 'o-', label='top-k (attention)')
    ax.plot(ks, [b['delta_auc_rand'] for b in per], 's-', label='random-k (mean)')
    wb = fidelity.get('wilcoxon_budget')
    if wb:
        ax.set_title('Wilcoxon(ΔAUC) p = %.3g' % wb['p_value'])
    ax.set_xlabel('ablated edges k')
    ax.set_ylabel('ΔAUC (intact - ablation)')
    ax.legend(fontsize=8)
    ax.set_xticks(ks)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out, dpi=300, bbox_inches='tight')
    plt.close(fig)


def make_figures(report, plot_dir, y_true, y_prob, names=None,
                 predictions_dir=PREDICTIONS_DIR):
    plot_dir = Path(plot_dir)
    plot_dir.mkdir(parents=True, exist_ok=True)
    files = []

    tag = (report.get('model') or 'gat')
    tag = '' if tag == 'gat' else '_%s' % tag
    roc = plot_dir / ('roc_overlay%s_s%d.png' % (tag, report['config']['seed']))
    plot_roc_overlay(predictions_dir, roc, seed=report['config']['seed'])
    files.append(str(roc))

    att = report['attention']
    vmin = min(float(np.nanmin(np.asarray(att['good_mean']))),
               float(np.nanmin(np.asarray(att['poor_mean']))))
    vmax = max(float(np.nanmax(np.asarray(att['good_mean']))),
               float(np.nanmax(np.asarray(att['poor_mean']))))
    for key, title in (('good_mean', 'Good outcome (CPC 1-2)'),
                       ('poor_mean', 'Poor outcome (CPC 3-5)'),
                       ('diff_poor_minus_good', 'Poor - Good')):
        out = plot_dir / ('heatmap_%s%s.png' % (key, tag))
        plot_heatmap(att[key], title, out, names=names, vmin=vmin, vmax=vmax)
        files.append(str(out))

    cm_out = plot_dir / ('confusion%s_05.png' % tag)
    plot_confusion(y_true, y_prob, 0.5, cm_out)
    files.append(str(cm_out))

    try:
        report_model = report.get('model') or 'gat'
        th = operational_3_threshold(
            report['config']['seed'], model=report_model.replace('gat_', ''))
        cm2 = plot_dir / ('confusion%s_op3.png' % tag)
        plot_confusion(y_true, y_prob, th, cm2)
        files.append(str(cm2))
    except FileNotFoundError:
        log.warning('eval report missing, skipping op_3 confusion matrix')

    cross = plot_dir / ('cross_modal_eeg2ecg%s.png' % tag)
    plot_cross_modal(att['edge_family'], cross, names=names)
    files.append(str(cross))

    ab = plot_dir / ('ablation_fidelity%s.png' % tag)
    plot_ablation(report['fidelity'], ab)
    files.append(str(ab))
    return files


def operational_3_threshold(seed, reports_dir=REPORTS_DIR, model='gat',
                            modality='eeg_ecg'):
    ev = json_load(reports_dir / ('eval_%s_%s_s%d.json' % (model, modality, seed)))
    return float(ev['clinical']['op_3']['threshold'])



def assemble_report(meta, group, fidelity, patient_ids, labels,
                    data='test', modality=None, model_tag=None):
    y = np.asarray([int(labels[p]) for p in patient_ids])
    return {
        'tool': 'interpret',
        'model': model_tag or MODEL,
        'modality': modality,
        'seed': int(meta['seed']) if 'seed' in meta else None,
        'data': data,
        'n_patients': int(len(patient_ids)),
        'n_good': int((y == 0).sum()),
        'n_poor': int((y == 1).sum()),
        'config': meta,
        'attention': group,
        'fidelity': fidelity,
    }


def main(argv=None):
    ap = argparse.ArgumentParser(
        description='Step 9: GAT attention interpretability + paper figures')
    ap.add_argument('--model', default=MODEL,
                    help='readout tag of the stored GAT run (default: gat)')
    ap.add_argument('--modality', default='eeg_ecg', choices=MODALITIES)
    ap.add_argument('--seed', type=int, default=SEED)
    ap.add_argument('--smoke', action='store_true',
                    help='balanced mini-plan (TE cache warm from a smoke run)')
    ap.add_argument('--limit', type=int, default=40,
                    help='smoke: balanced mini-plan over N patients (>=20)')
    ap.add_argument('--data', default='test', choices=('test', 'val'),
                    help='patient pool: test holdout or CV val pool')
    ap.add_argument('--device', default='auto', choices=('auto', 'cpu', 'cuda'))
    ap.add_argument('--k-grid', default='2,4,6,8,10,15,20',
                    help='comma-separated ablation budgets')
    ap.add_argument('--n-random', type=int, default=10)
    ap.add_argument('--jobs', type=int, default=8,
                    help='TE precompute parallelism for missing patients')
    ap.add_argument('--no-figures', action='store_true')
    ap.add_argument('--list', action='store_true',
                    help='list stored holdout prediction runs')
    args = ap.parse_args(argv)

    if args.list:
        runs = evaluate.available_runs(PREDICTIONS_DIR)
        for model, modality, seed in runs:
            print('run: model=%s modality=%s seed=%s' % (model, modality, seed))
        if not runs:
            print('no stored runs (val+holdout npz) in %s' % PREDICTIONS_DIR)
        return

    k_grid = [int(x) for x in args.k_grid.split(',') if x.strip()]
    device = _resolve_device(
        None if args.device == 'auto' else torch.device(args.device))
    set_seed(args.seed)
    logging.basicConfig(level=logging.INFO)

    md = load_patient_outcomes(METADATA_FILE)
    plan = make_plan(md, smoke=args.smoke, limit=args.limit, seed=args.seed)
    labels = dict(zip(md['patient_id'], md['outcome_label']))

    log.info('reloading %s/%s model + holdout graph', args.model, args.modality)
    edge_index, edge_weight = holdout_graph(plan, args.modality, jobs=args.jobs)
    edge_weight = normalise_edges(edge_weight)
    n_nodes = int(edge_index.max()) + 1
    log.info('holdout graph: %d nodes, %d edges', n_nodes, int(edge_index.shape[1]))

    df = load_features(strict=False)
    df = df[df['Patient_ID'].isin(plan_patients(plan))]
    nfm = build_node_features(df, args.modality, validity=load_validity())
    expected_in = int(nfm.n_features_per_node)

    log.info('reloading %s/%s model', args.model, args.modality)
    model, meta = load_final_model(args.modality, args.seed)
    if meta['in_channels'] != expected_in:
        if not args.smoke:
            raise ValueError(
                'stored final model uses in_channels=%d but the current '
                'features are %d — re-run run_experiments with the current '
                'convention (full run) '
                'or use --smoke to train a demo GAT' %
                (meta['in_channels'], expected_in))
        log.warning('stored model in_channels=%d != features %d; '
                    'falling back to a smoke demo model',
                    meta['in_channels'], expected_in)
        model, meta = train_demo_gat(nfm, plan, edge_index, edge_weight,
                                     device, seed=args.seed)
    model.to(device)
    meta['seed'] = args.seed

    patient_ids = np.sort(
        plan.test_patients if args.data == 'test' else plan.cv_pool_patients)
    log.info('attention extraction over %d patients', len(patient_ids))
    maps = attention_heatmaps(model, nfm, patient_ids, edge_index,
                              edge_weight, device)

    hub = ECG_NODE_INDEX if args.modality == 'eeg_ecg' else None
    group = group_heatmaps(maps, labels, patient_ids, hub_node=hub)

    log.info('fidelity ablation (k-grid=%s, n_random=%d)',
             k_grid, args.n_random)
    fidelity = ablation_fidelity(model, nfm, patient_ids, labels, maps,
                                 edge_index, edge_weight, device,
                                 k_grid=k_grid, n_random=args.n_random,
                                 seed=args.seed)

    report = assemble_report(meta, group, fidelity, patient_ids, labels,
                             data=args.data, modality=args.modality,
                             model_tag=args.model)
    report_path = (REPORTS_DIR
                   / ('interpret_%s_%s_s%d.json'
                      % (args.model, args.modality, args.seed)))
    save_json(report_path, report)
    log.info('report written to %s', report_path)

    if not args.no_figures:
        try:
            names = channel_names(patient_ids[0])
        except (FileNotFoundError, KeyError):
            names = None
        if len(names) != n_nodes:
            names = None
        y_true = np.asarray([int(labels[p]) for p in patient_ids])
        y_prob = np.asarray([maps[p]['prob'] for p in patient_ids])
        files = make_figures(report, PLOTS_DIR, y_true, y_prob, names=names)
        report['figures'] = files
        save_json(report_path, report)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())