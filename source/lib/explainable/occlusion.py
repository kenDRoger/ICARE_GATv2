import numpy as np
import torch
from torch_geometric.data import Batch, Data

N_NODES = 20


def _keep_mask(edge_index, drop_edge=None, drop_node=None):
    keep = np.ones(edge_index.shape[1], dtype=bool)
    if drop_edge is not None:
        keep[int(drop_edge)] = False
    if drop_node is not None:
        touch = (edge_index[0] == drop_node) | (edge_index[1] == drop_node)
        keep &= ~touch
    return keep


def _batched_probs(model, x_clips, edge_index, edge_weight, device):
    graphs = [Data(x=torch.as_tensor(np.asarray(x, np.float32)),
                   edge_index=torch.as_tensor(edge_index),
                   edge_weight=torch.as_tensor(np.asarray(edge_weight, np.float32)))
              for x in x_clips]
    b = Batch.from_data_list(graphs).to(device)
    with torch.no_grad():
        out = model(b.x, b.edge_index, b.edge_weight, b.batch)
    return out.reshape(-1).cpu().numpy()


def patient_prob(model, nfm, pid, edge_index, edge_weight, device,
                 drop_edge=None, drop_node=None, cache=None):
    x_all = cache if cache is not None else nfm.node_features()
    idx = np.flatnonzero(nfm.patient_ids == pid)
    if idx.size == 0:
        raise KeyError('patient %r not in the feature matrix' % (pid,))
    keep = _keep_mask(edge_index, drop_edge, drop_node)
    probs = _batched_probs(model, x_all[idx], edge_index[:, keep],
                           edge_weight[keep], device)
    return float(probs.mean())


def intact_probabilities(model, nfm, pids, edge_index, edge_weight, device):
    x_all = nfm.node_features()
    return {pid: patient_prob(model, nfm, pid, edge_index, edge_weight,
                              device, cache=x_all) for pid in pids}


def edge_deltas(model, nfm, pids, intact, edge_index, edge_weight, device,
                edges):
    x_all = nfm.node_features()
    out = np.zeros((len(pids), len(edges)), dtype=np.float64)
    for j, e in enumerate(edges):
        for i, pid in enumerate(pids):
            p = patient_prob(model, nfm, pid, edge_index, edge_weight, device,
                             drop_edge=e, cache=x_all)
            out[i, j] = intact[pid] - p
    return out


def node_deltas(model, nfm, pids, intact, edge_index, edge_weight, device):
    x_all = nfm.node_features()
    n_nodes = int(np.asarray(edge_index).max()) + 1
    out = np.zeros((len(pids), n_nodes), dtype=np.float64)
    for n in range(n_nodes):
        for i, pid in enumerate(pids):
            p = patient_prob(model, nfm, pid, edge_index, edge_weight, device,
                             drop_node=n, cache=x_all)
            out[i, n] = intact[pid] - p
    return out


def edge_table(edge_index, edge_weight):
    names = eeg_names() + ['ECG']
    return [dict(index=int(i), src=int(edge_index[0, i]),
                 dst=int(edge_index[1, i]),
                 src_name=names[int(edge_index[0, i])],
                 dst_name=names[int(edge_index[1, i])],
                 weight=float(edge_weight[i]),
                 self_loop=bool(edge_index[0, i] == edge_index[1, i]))
            for i in range(edge_index.shape[1])]


def eeg_names():
    from features.parquet_loader import STANDARD_EEG_CHANNELS
    return list(STANDARD_EEG_CHANNELS[:19])
