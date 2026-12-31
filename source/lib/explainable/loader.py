import numpy as np
import torch

MODALITY = 'eeg_ecg'
SEED = 42


def clip_probabilities(model, nfm, pid, edge_index, edge_weight, device='cpu'):
    idx = np.flatnonzero(nfm.patient_ids == pid)
    if idx.size == 0:
        raise KeyError('patient %r not in the node-feature matrix' % (pid,))
    x_all = nfm.node_features()
    ei = torch.as_tensor(np.asarray(edge_index, dtype=np.int64), device=device)
    ew = torch.as_tensor(np.asarray(edge_weight, dtype=np.float32),
                         device=device)
    probs = []
    with torch.no_grad():
        for i in idx:
            x = torch.as_tensor(np.asarray(x_all[i], dtype=np.float32),
                                device=device)
            probs.append(float(model(x, ei, ew).reshape(())))
    return np.asarray(probs, dtype=np.float64)


def patient_probability(model, nfm, pid, edge_index, edge_weight,
                        device='cpu'):
    return float(clip_probabilities(model, nfm, pid, edge_index, edge_weight,
                                    device).mean())


def load_all(modality=MODALITY, seed=SEED, device='cpu'):
    import sys
    from pathlib import Path
    root = Path(__file__).resolve().parents[3]
    lib = Path(__file__).resolve().parents[1]
    if str(lib) not in sys.path:
        sys.path.insert(0, str(lib))

    import interpret
    from cv import build_plan, load_patient_outcomes
    from features.node_features import build_node_features
    from features.parquet_loader import load_features, load_validity
    from graph.fold_graphs import plan_patients
    from paths import METADATA_FILE, PREDICTIONS_DIR

    md = load_patient_outcomes(METADATA_FILE)
    plan = build_plan(md, seed=seed)
    edge_index, edge_weight = interpret.holdout_graph(plan, modality)
    edge_weight = interpret.normalise_edges(edge_weight)

    df = load_features(strict=False)
    df = df[df['Patient_ID'].isin(plan_patients(plan))]
    nfm = build_node_features(df, modality, validity=load_validity())

    model, meta = interpret.load_final_model(modality, seed)
    model.to(device).eval()

    archive = Path(PREDICTIONS_DIR) / (
        'holdout_gat_%s_s%d.npz' % (modality, seed))
    arch = {}
    if archive.exists():
        with np.load(archive, allow_pickle=True) as z:
            arch = dict(zip(z['patient_id'].astype(str),
                            z['prob'].astype(float)))
    return {
        'root': root,
        'plan': plan,
        'edge_index': edge_index,
        'edge_weight': edge_weight,
        'nfm': nfm,
        'model': model,
        'meta': meta,
        'archive': arch,
        'pids': sorted(arch) if arch else sorted(set(nfm.patient_ids)),
    }
