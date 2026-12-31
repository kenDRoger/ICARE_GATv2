import argparse
import copy
import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from cv import Fold
from dataset import make_gat_data_list
from samplers import make_class_weighted_sampler
from utils import compute_metrics, patient_level_probs, set_seed

log = logging.getLogger('icare_model.train')

DEFAULT_TRAIN_CONFIG = {
    'batch_size': 32,
    'lr': 1e-3,
    'weight_decay': 1e-4,
    'max_epochs': 200,
    'patience': 10,
    'artificial_mask_prob': 0.0,
    'sampler_seed': 42,
    'num_workers': 0,
    'mil': False,
    'pos_weight': None,
    'label_smoothing': 0.0,
    'focal_gamma': 0.0,
    'dropedge_p': 0.0,
    'swa_epochs': 0,
}


@dataclass
class TrainResult:
    model: object
    best_auc: float
    best_epoch: int
    history: list
    metrics: dict
    best_state: dict


def _resolve_device(device=None):
    if device is None:
        return torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    return torch.device(device)



def apply_artificial_masking(x, prob, generator=None):
    if prob is None or float(prob) <= 0.0:
        return x
    n_feat = x.size(1) - 4
    observed = x[:, 4:] > 0
    mask = (torch.rand(x.size(0), n_feat, device=x.device, generator=generator)
            < float(prob)) & observed
    if not bool(mask.any()):
        return x
    x = x.clone()
    x[:, :n_feat] = x[:, :n_feat] * (~mask).float()
    x[:, 4:] = x[:, 4:] * (~mask).float()
    return x



def build_gat_data_list(nfm, edge_index, edge_weight):
    ew = np.asarray(edge_weight, dtype=np.float32)
    ew_max = float(ew.max()) if ew.size else 1.0
    if ew_max > 0:
        ew = ew / ew_max
    return make_gat_data_list(nfm, edge_index, ew)


def make_loaders(data_list, train_idx, val_idx, batch_size, sampler_seed=42,
                 num_workers=0):
    from torch_geometric.loader import DataLoader

    train_data = [data_list[i] for i in train_idx]
    val_data = [data_list[i] for i in val_idx]
    train_labels = np.asarray([d.y.item() for d in train_data])
    sampler = make_class_weighted_sampler(train_labels, seed=sampler_seed)
    train_loader = DataLoader(train_data, batch_size=batch_size, sampler=sampler,
                              num_workers=num_workers)
    val_loader = DataLoader(val_data, batch_size=batch_size, shuffle=False,
                            num_workers=num_workers)
    return train_loader, val_loader



class BagDataset(torch.utils.data.Dataset):

    def __init__(self, data_list, patient_idx):
        self.bags = {}
        for i in patient_idx:
            self.bags.setdefault(data_list[i].patient_id, []).append(
                data_list[i])
        self.pids = sorted(self.bags, key=repr)

    def __len__(self):
        return len(self.pids)

    def __getitem__(self, i):
        return self.bags[self.pids[i]]


def make_bag_loaders(data_list, train_idx, val_idx, sampler_seed=42,
                      num_workers=0):
    from torch_geometric.data import Batch
    from torch.utils.data import DataLoader as _TorchDataloader

    def _bag_collate(items):
        bag = items[0] if len(items) == 1 and isinstance(items[0], list) \
            else items
        flat = list(bag)
        return Batch.from_data_list(flat)

    train_bags = BagDataset(data_list, train_idx)
    val_bags = BagDataset(data_list, val_idx)
    g = torch.Generator()
    g.manual_seed(int(sampler_seed))
    train_loader = _TorchDataloader(
        train_bags, batch_size=1, shuffle=True, num_workers=num_workers,
        collate_fn=_bag_collate, generator=g)
    val_loader = _TorchDataloader(val_bags, batch_size=1, shuffle=False,
                                  num_workers=num_workers,
                                  collate_fn=_bag_collate)
    return train_loader, val_loader


def _drop_edges(ei, ew, p, generator):
    if p <= 0:
        return ei, ew
    keep = (torch.rand(ei.size(1), device=ei.device, generator=generator) >= p)
    loop = ei[0] == ei[1]
    keep = keep | loop
    return ei[:, keep], ew[keep]


def _mk_generator(device, seed=None):
    gen = torch.Generator(device=device)
    if seed is not None:
        gen.manual_seed(int(seed))
    return gen


def train_epoch(model, train_loader, optimizer, device, mask_aug_prob=0.0,
                generator=None, pos_weight=None, label_smoothing=0.0,
                dropedge_p=0.0, dropedge_gen=None, focal_gamma=0.0):
    model.train()
    total_loss, total_n = 0.0, 0
    for batch in train_loader:
        x = apply_artificial_masking(batch.x.to(device), mask_aug_prob, generator)
        y = batch.y.to(device).view(-1)
        optimizer.zero_grad()
        ei = batch.edge_index.to(device)
        ew = batch.edge_weight.to(device)
        if dropedge_p > 0:
            ei, ew = _drop_edges(ei, ew, dropedge_p, dropedge_gen)
        out = model(x, ei, ew, batch.batch.to(device))
        if label_smoothing > 0:
            y = y * (1.0 - label_smoothing) + 0.5 * label_smoothing
        if focal_gamma > 0:
            with torch.no_grad():
                mod = (1.0 - out).clamp_min(1e-6) ** focal_gamma
            if pos_weight not in (None, 1, 0):
                w = mod * (y * float(pos_weight) + (1 - y))
            else:
                w = mod
            loss = F.binary_cross_entropy(out, y, weight=w)
        elif pos_weight not in (None, 1, 0):
            w = y * float(pos_weight) + (1 - y)
            loss = F.binary_cross_entropy(out, y, weight=w)
        else:
            loss = F.binary_cross_entropy(out, y)

        loss.backward()
        optimizer.step()
        with torch.no_grad():
            total_loss += float(loss.item()) * y.size(0)
            total_n += y.size(0)
    return total_loss / max(total_n, 1)


def train_epoch_mil(model, train_loader, optimizer, device,
                    mask_aug_prob=0.0, generator=None):
    model.train()
    total_loss, total_n = 0.0, 0
    for batch in train_loader:
        x = apply_artificial_masking(batch.x.to(device), mask_aug_prob, generator)
        pids = batch.get('patient_id', None) if hasattr(batch, 'get') \
            else getattr(batch, 'patient_id', None)
        if isinstance(pids, list):
            bag_pid = int(pids[0])
        else:
            bag_pid = int(pids)
        optimizer.zero_grad()
        prob_bag = model(x, batch.edge_index.to(device),
                         batch.edge_weight.to(device),
                         batch.batch.to(device),
                         bag_pids=torch.full((x.size(0),), bag_pid,
                                             device=device))
        y_bag = batch.y.reshape(-1)[0].view(1).to(device)
        loss = F.binary_cross_entropy(prob_bag, y_bag)
        loss.backward()
        optimizer.step()
        with torch.no_grad():
            total_loss += float(loss.item()) * 1
            total_n += 1
    return total_loss / max(total_n, 1)


def evaluate_fold(model, val_loader, nfm, val_idx, device, mil=False):
    model.eval()
    clip_probs = []
    with torch.no_grad():
        for batch in val_loader:
            if mil:
                pids_raw = batch.get('patient_id') if hasattr(batch, 'get') \
                    else getattr(batch, 'patient_id')
                bag_pid = int(pids_raw[0]) if isinstance(pids_raw, list) \
                    else int(pids_raw)
                out = model(batch.x.to(device),
                            batch.edge_index.to(device),
                            batch.edge_weight.to(device),
                            batch.batch.to(device),
                            bag_pids=torch.full((batch.x.size(0),), bag_pid,
                                                device=device))
                clip_probs.append(np.full(batch.y.numel(),
                                          float(out.reshape(-1)[0])))
            else:
                out = model(batch.x.to(device), batch.edge_index.to(device),
                            batch.edge_weight.to(device), batch.batch.to(device))
                clip_probs.append(np.atleast_1d(out.cpu().numpy()))
    probs = np.concatenate(clip_probs) if clip_probs else np.array([])
    clip_df = pd.DataFrame({'patient_id': nfm.patient_ids[val_idx],
                            'outcome': nfm.labels[val_idx]})
    _, y_pat, p_pat = patient_level_probs(clip_df, probs)
    return compute_metrics(y_pat, p_pat), probs



def _clips_for_patients(nfm, patients):
    return np.flatnonzero(np.isin(nfm.patient_ids, np.asarray(patients)))


def fit(model, nfm, fold, edge_index, edge_weight, config=None, device=None,
        data_list=None, history_path=None):
    config = dict(DEFAULT_TRAIN_CONFIG, **(config or {}))
    device = _resolve_device(device)
    set_seed(int(config['sampler_seed']))

    if data_list is None:
        data_list = build_gat_data_list(nfm, edge_index, edge_weight)
    train_idx = _clips_for_patients(nfm, fold.train)
    val_idx = _clips_for_patients(nfm, fold.val)
    if config['mil']:
        train_loader, val_loader = make_bag_loaders(
            data_list, train_idx, val_idx,
            sampler_seed=config['sampler_seed'],
            num_workers=config['num_workers'])
    else:
        train_loader, val_loader = make_loaders(
            data_list, train_idx, val_idx,
            batch_size=config['batch_size'],
            sampler_seed=config['sampler_seed'],
            num_workers=config['num_workers'])

    model = model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config['lr'],
                                 weight_decay=config['weight_decay'])
    rng = torch.Generator(device=device)
    rng.manual_seed(int(config['sampler_seed']))

    best_auc = float('-inf')
    best_epoch = 0
    best_metrics = None
    best_state = copy.deepcopy(model.state_dict())
    patience_left = int(config['patience'])
    _swa_states = []
    history = []

    for epoch in range(1, int(config['max_epochs']) + 1):
        if config['mil']:
            loss = train_epoch_mil(model, train_loader, optimizer, device,
                                   config['artificial_mask_prob'], rng)
            metrics, _ = evaluate_fold(model, val_loader, nfm, val_idx,
                                       device, mil=True)
        else:
            loss = train_epoch(model, train_loader, optimizer, device,
                               config['artificial_mask_prob'], rng,
                               pos_weight=config.get('pos_weight'),
                               label_smoothing=float(
                                   config.get('label_smoothing') or 0.0),
                               dropedge_p=float(config.get('dropedge_p') or 0.0),
                               dropedge_gen=(_mk_generator(device, config.get('sampler_seed'))
                                             if config.get('dropedge_p', 0)
                                             else None),
                               focal_gamma=float(
                                   config.get('focal_gamma') or 0.0))
            metrics, _ = evaluate_fold(model, val_loader, nfm, val_idx, device)
        auc = metrics['auc']
        improved = bool(np.isfinite(auc) and auc > best_auc)
        if improved:
            best_auc = auc
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            best_metrics = metrics
            patience_left = int(config['patience'])
        else:
            patience_left -= 1
        swa_epochs = int(config.get('swa_epochs') or 0)
        if swa_epochs and epoch > best_epoch and patience_left > 0:
            _swa_states.append(copy.deepcopy(model.state_dict()))
            if len(_swa_states) > swa_epochs:
                _swa_states.pop(0)

        history.append({
            'epoch': epoch,
            'train_loss': loss,
            'n_train': int(len(train_idx)),
            'n_val': int(len(val_idx)),
            **{k: metrics[k] for k in ('auc', 'auprc') if k in metrics},
            'best_auc': best_auc if best_metrics is not None else None,
            'best_epoch': best_epoch,
        })
        log.info('epoch %3d | loss %.4f | val auc %.4f | auprc %.4f | '
                 'best %.4f (ep %d) | pat %d',
                 epoch, loss, metrics.get('auc', float('nan')),
                 metrics.get('auprc', float('nan')),
                 best_auc if np.isfinite(best_auc) else float('nan'),
                 best_epoch, patience_left)
        if patience_left <= 0:
            log.info('early stop at epoch %d (patience %d)',
                     epoch, config['patience'])
            break

    swa_state, swa_auc = None, float('-inf')
    if swa_epochs and len(_swa_states) >= 2:
        swa_state = {k: torch.mean(torch.stack(
            [sd[k].float() for sd in _swa_states]), dim=0).to(
            _swa_states[0][k].dtype) for k in best_state}
        model.load_state_dict(swa_state)
        c_m, _ = evaluate_fold(model, val_loader, nfm, val_idx, device)
        swa_auc = c_m.get('auc', float('-inf'))
    if swa_auc is not None and np.isfinite(swa_auc) and swa_auc > best_auc:
        log.info('SWA accepted: auc %.4f > best %.4f (epoch %d mean of %d '
                 'plateau states)', swa_auc, best_auc, best_epoch,
                 len(_swa_states))
        best_auc, best_state, best_metrics = swa_auc, swa_state, c_m
    model.load_state_dict(best_state)
    try:
        del optimizer
    except NameError:
        pass
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    if history_path is not None:
        import json
        from pathlib import Path
        p = Path(history_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps({
            'history': history,
            'epochs_run': len(history),
            'best_epoch': int(best_epoch),
            'best_auc': float(best_auc) if np.isfinite(best_auc) else None,
        }, indent=2))
    return TrainResult(model=model, best_auc=best_auc, best_epoch=best_epoch,
                       history=history, metrics=best_metrics or {},
                       best_state=best_state)



def _fold_by_number(plan, k):
    for f in plan.folds:
        if f.number == k:
            return f
    raise ValueError('fold %d not in plan' % k)


def main(argv=None):
    ap = argparse.ArgumentParser(description='train.py smoke run')
    ap.add_argument('--epochs', type=int, default=8)
    ap.add_argument('--patience', type=int, default=3)
    ap.add_argument('--mask', type=float, default=0.0,
                    help='artificial mask prob (default 0.0; HPO {0.0,0.1,0.2})')
    ap.add_argument('--batch', type=int, default=32)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--device', default='auto', choices=('auto', 'cpu', 'cuda'),
                    help='compute device (default auto: CUDA if available, else CPU)')
    args = ap.parse_args(argv)
    device = _resolve_device(None if args.device == 'auto' else args.device)
    logging.basicConfig(level=logging.INFO, format='%(message)s')
    log.info('device: %s', device)

    from cv import build_plan, load_patient_outcomes
    from features.node_features import build_node_features
    from graph import fold_graphs as fg
    from graph.fold_graphs import build_fold_graphs
    from models.gat import GATv2Model
    import features.parquet_loader as pl

    md = load_patient_outcomes()
    keep = set(md[md['outcome_label'] == 0]['patient_id'].tolist()[:20]) \
        | set(md[md['outcome_label'] == 1]['patient_id'].tolist()[:20])
    plan = build_plan(md[md['patient_id'].isin(keep)], n_splits=3)

    sub = pl.load_features(strict=False)
    sub = sub[sub['Patient_ID'].isin(keep)]
    nfm = build_node_features(sub, 'eeg_ecg', validity=pl.load_validity())

    store = fg.precompute_plan_te(plan, jobs=4)
    graphs = build_fold_graphs(store, plan, fg.DEFAULT_TOPOLOGY, 'eeg_ecg')
    ei, ew = graphs[1]

    model = GATv2Model(hidden=16, n_layers=2, n_heads=2)
    result = fit(model, nfm, _fold_by_number(plan, 1), ei, ew,
                 config={'max_epochs': args.epochs, 'patience': args.patience,
                         'artificial_mask_prob': args.mask,
                         'batch_size': args.batch, 'sampler_seed': args.seed},
                 device=device)
    print('\nbest AUC %.4f @ epoch %d (fold 1, %d train / %d val patients)'
          % (result.best_auc, result.best_epoch,
             result.history[0]['n_train'], result.history[0]['n_val']))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())