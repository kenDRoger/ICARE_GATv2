import numpy as np


def build_adjacency(te_mean, n_nodes, mode='topk', k=5, threshold=0.0,
                    directed=True, weighted=True, seed=None):
    te_mean = np.asarray(te_mean, dtype=np.float32)
    n_nodes = int(n_nodes)
    if te_mean.shape != (n_nodes, n_nodes):
        raise ValueError(f'TE matrix shape {te_mean.shape} != expected {(n_nodes, n_nodes)}')

    if not directed:
        te_mean = (te_mean + te_mean.T) / 2.0

    rows, cols, weights = [], [], []

    if mode == 'full':
        for i in range(n_nodes):
            for j in range(n_nodes):
                if i != j and te_mean[i, j] > 0:
                    rows.append(i); cols.append(j); weights.append(te_mean[i, j])
    elif mode == 'topk':
        for i in range(n_nodes):
            order = np.argsort(te_mean[i])[::-1]
            n_keep = 0
            for j in order:
                if i == j:
                    continue
                if n_keep >= k:
                    break
                if te_mean[i, j] > 0:
                    rows.append(i); cols.append(int(j)); weights.append(float(te_mean[i, j]))
                    n_keep += 1
    elif mode == 'threshold':
        for i in range(n_nodes):
            for j in range(n_nodes):
                if i != j and te_mean[i, j] > threshold:
                    rows.append(i); cols.append(j); weights.append(te_mean[i, j])
    elif mode == 'random':
        if seed is None:
            raise ValueError("mode='random' requires an explicit seed")
        n_edges = 0
        for i in range(n_nodes):
            n_pos = int(np.count_nonzero(te_mean[i] > 0))
            if te_mean[i, i] > 0:
                n_pos -= 1
            n_edges += min(int(k), n_pos)
        off = np.argwhere(~np.eye(n_nodes, dtype=bool))
        draw = np.sort(np.random.default_rng(seed).choice(
            off.shape[0], size=n_edges, replace=False))
        for i, j in off[draw]:
            rows.append(int(i)); cols.append(int(j))
            weights.append(float(te_mean[int(i), int(j)]))
    else:
        raise ValueError(f'Unknown adjacency mode: {mode}')

    edge_weight = np.asarray(weights, dtype=np.float32)
    if edge_weight.size and float(edge_weight.max()) > 0.0:
        edge_weight = edge_weight / float(edge_weight.max())

    rows.extend(range(n_nodes))
    cols.extend(range(n_nodes))
    edge_weight = np.concatenate(
        [edge_weight, np.ones(n_nodes, dtype=np.float32)])

    edge_index = np.stack([np.asarray(rows, dtype=np.int64),
                           np.asarray(cols, dtype=np.int64)], axis=0)
    edge_weight = np.asarray(edge_weight, dtype=np.float32)
    if not weighted:
        edge_weight = np.ones_like(edge_weight, dtype=np.float32)

    return edge_index, edge_weight
