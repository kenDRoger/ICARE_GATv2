import numpy as np

from features.node_features import MODALITIES
from graph import fold_graphs as fg
from graph.adjacency import build_adjacency

FULL_NODES = int(len(fg.node_indices('eeg_ecg')))


def _load_patient_te(store, patient_id):
    try:
        te = np.asarray(store[patient_id], dtype=np.float32)
    except (KeyError, FileNotFoundError) as exc:
        raise KeyError(
            'no cached TE matrix for patient %r' % (patient_id,)) from exc
    expected = (FULL_NODES, FULL_NODES)
    if te.shape != expected:
        raise ValueError(
            'TE matrix for patient %r has shell %s, expected %s'
            % (patient_id, te.shape, expected))
    return te


def build_patient_graph(store, patient_id, topology=None, modality='eeg_ecg'):
    assert modality in MODALITIES, "unknown modality: %s" % modality
    te = _load_patient_te(store, patient_id)
    idx = fg.node_indices(modality)
    return fg.graph_for(te[np.ix_(idx, idx)], topology, len(idx))


def fold_patient_graph(store, plan, k, patient_id, topology=None,
                       modality='eeg_ecg'):
    fold = fg._fold_by_number(plan, k)
    members = set(fold.train.tolist()) | set(fold.val.tolist())
    if patient_id not in members:
        raise ValueError('patient %r is not in fold %d' % (patient_id, k))
    return build_patient_graph(store, patient_id, topology, modality)



def _complete_te(n_nodes):
    return (np.ones((n_nodes, n_nodes), dtype=np.float32)
            - np.eye(n_nodes, dtype=np.float32))


def random_graph(seed, n_nodes=FULL_NODES, k=5, directed=True, weighted=True):
    return build_adjacency(_complete_te(n_nodes), n_nodes, mode='random',
                           k=k, seed=seed, directed=directed, weighted=weighted)


def full_graph(n_nodes=FULL_NODES, directed=True, weighted=True):
    return build_adjacency(_complete_te(n_nodes), n_nodes, mode='full',
                           directed=directed, weighted=weighted)
