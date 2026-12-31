
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import sys
import tempfile
from pathlib import Path
from datetime import datetime
import time

if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%H:%M:%S",
        stream=sys.stdout,
        force=True,
    )
BOOT_LOG = logging.getLogger("default_gat.startup")
if __name__ == "__main__":
    BOOT_LOG.info("[STARTUP 1/4] Python process started.")
    BOOT_LOG.info("[STARTUP 2/4] Importing NumPy, pandas, and PyTorch...")

import numpy as np
import pandas as pd
import torch

if __name__ == "__main__":
    BOOT_LOG.info("Core scientific libraries imported.")

SRC_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SRC_DIR.parents[1]
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

if __name__ == "__main__":
    BOOT_LOG.info("[STARTUP 3/4] Importing ICARE project modules...")

from paths import (  # noqa: E402
    PARQUET_FILE,
    MODELS_DIR,
    PREDICTIONS_DIR,
    REPORTS_DIR,
    LOGS_DIR,
    ensure_dirs,
)
from cv import (  # noqa: E402
    CVPlan,
    stratified_holdout,
    stratified_kfold_patients,
)
from features.parquet_loader import (  # noqa: E402
    STANDARD_EEG_CHANNELS,
    BANDS,
    EEG_FEATURE_COLUMNS,
    HRV_FEATURE_COLUMNS,
    add_relative_power,
)
from features.node_features import build_node_features  # noqa: E402
from graph.transfer_entropy import (  # noqa: E402
    TransferEntropyStore,
    _active_signal_dir,
)
from graph.fold_graphs import (  # noqa: E402
    DEFAULT_TOPOLOGY,
    build_fold_graphs,
    plan_patients,
)
from models.gat import GATv2Model  # noqa: E402
from train import (  # noqa: E402
    DEFAULT_TRAIN_CONFIG,
    build_gat_data_list,
    fit,
    make_loaders,
    train_epoch,
)
from utils import (  # noqa: E402
    compute_metrics,
    patient_level_probs,
    set_seed,
)

if __name__ == "__main__":
    BOOT_LOG.info("[STARTUP 4/4] Importing PyTorch Geometric...")
try:
    from torch_geometric.loader import DataLoader as PyGDataLoader
except ImportError as exc:  # pragma: no cover
    raise ImportError(
        "torch-geometric is required. Install a PyTorch-Geometric build "
        "compatible with your installed PyTorch version."
    ) from exc

LOG = logging.getLogger("default_gat")
if __name__ == "__main__":
    BOOT_LOG.info("All imports completed. Entering the training script.")

DEFAULT_MODEL_CONFIG = {
    "hidden": 64,
    "n_layers": 2,
    "n_heads": 4,
    "dropout": 0.2,
    "weighted": True,
    "edge_feature": False,
    "mil_heads": 0,
}

BASELINE_TRAIN_CONFIG = dict(DEFAULT_TRAIN_CONFIG)


def configure_run_logging(seed: int) -> Path:
    ensure_dirs()
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path = LOGS_DIR / f"default_gat_s{seed}_{timestamp}.log"
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler(log_path, encoding="utf-8"),
        ],
        force=True,
    )
    return log_path


def _canonical_patient_id(value: object) -> str:
    text = str(value).strip()
    if text.lower().endswith("_late"):
        text = text[:-5]
    if text.endswith(".0") and text[:-2].isdigit():
        text = text[:-2]
    if text.isdigit():
        return text.zfill(4)
    return text


def load_feature_table(table_path: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    if not table_path.exists():
        raise FileNotFoundError(f"Feature table not found: {table_path}")

    suffix = table_path.suffix.lower()
    if suffix in {".parquet", ".pq"}:
        df = pd.read_parquet(table_path)
    elif suffix == ".csv":
        df = pd.read_csv(table_path, dtype={"Patient_ID": "string"})
    else:
        raise ValueError("Table must be a .parquet, .pq, or .csv file.")

    df.columns = [str(c).strip() for c in df.columns]
    required = (
        ["Patient_ID", "Clip", "Outcome_Label"]
        + EEG_FEATURE_COLUMNS
        + HRV_FEATURE_COLUMNS
    )
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(
            "The input table is missing required columns:\n  "
            + "\n  ".join(missing)
        )

    raw_ids = df["Patient_ID"].astype("string").str.strip()
    if raw_ids.isna().any():
        raise ValueError("Patient_ID contains missing values.")
    late_suffix = raw_ids.str.lower().str.endswith("_late", na=False)
    if "Window" in df.columns:
        existing_window = df["Window"].astype("string").str.lower()
        df["Window"] = existing_window.fillna(
            pd.Series(np.where(late_suffix, "late", "early"), index=df.index)
        )
        df.loc[late_suffix, "Window"] = "late"
    else:
        df["Window"] = np.where(late_suffix, "late", "early")
    df["Patient_ID"] = raw_ids.map(_canonical_patient_id)

    if df["Patient_ID"].isna().any():
        raise ValueError("Patient_ID contains missing values.")
    df["Clip"] = pd.to_numeric(df["Clip"], errors="raise").astype(np.int64)
    df["Outcome_Label"] = pd.to_numeric(
        df["Outcome_Label"], errors="raise"
    ).astype(np.int64)
    for column in EEG_FEATURE_COLUMNS + HRV_FEATURE_COLUMNS:
        df[column] = pd.to_numeric(df[column], errors="coerce")
    if not set(df["Outcome_Label"].unique()).issubset({0, 1}):
        raise ValueError("Outcome_Label must use 0=Good and 1=Poor.")

    validity = df[["Patient_ID", "Clip", "Window"] + HRV_FEATURE_COLUMNS].copy()
    validity[HRV_FEATURE_COLUMNS] = validity[HRV_FEATURE_COLUMNS].notna()

    eeg_missing = int(df[EEG_FEATURE_COLUMNS].isna().sum().sum())
    if eeg_missing:
        raise ValueError(
            f"Found {eeg_missing} missing EEG band-power values. "
            "Resolve these in the feature-extraction stage before GAT training."
        )

    hrv_filled = df.groupby("Patient_ID")[HRV_FEATURE_COLUMNS].transform(
        lambda col: col.fillna(col.median())
    )
    hrv_filled = hrv_filled.fillna(df[HRV_FEATURE_COLUMNS].median())
    df[HRV_FEATURE_COLUMNS] = hrv_filled
    if df[HRV_FEATURE_COLUMNS].isna().any().any():
        raise ValueError(
            "At least one HRV column is entirely missing, so it cannot be "
            "imputed. Check SDNN/RMSSD/LF/HF in the input table."
        )
    if (df[HRV_FEATURE_COLUMNS] < 0).any().any():
        raise ValueError("HRV values must be non-negative before log1p().")

    df = add_relative_power(df)

    sort_cols = ["Patient_ID", "Window"]
    if "Start_Time" in df.columns:
        df["Start_Time"] = pd.to_numeric(df["Start_Time"], errors="coerce")
        sort_cols.append("Start_Time")
    else:
        sort_cols.append("Clip")
    df = df.sort_values(sort_cols, kind="mergesort").reset_index(drop=True)
    validity = validity.sort_values(
        ["Patient_ID", "Window", "Clip"], kind="mergesort"
    ).reset_index(drop=True)

    duplicate_keys = df.duplicated(["Patient_ID", "Window", "Clip"])
    if duplicate_keys.any():
        examples = df.loc[duplicate_keys, ["Patient_ID", "Window", "Clip"]].head()
        raise ValueError(
            "Duplicate Patient_ID/Window/Clip rows were found. Examples:\n"
            + examples.to_string(index=False)
        )

    if not np.isfinite(df[EEG_FEATURE_COLUMNS + HRV_FEATURE_COLUMNS].to_numpy()).all():
        raise ValueError("Non-finite EEG/HRV values remain after preprocessing.")

    return df, validity


def make_patient_cv_plan(df: pd.DataFrame, holdout_fraction: float,
                         n_folds: int, seed: int):
    patient_outcomes = (
        df.groupby("Patient_ID")["Outcome_Label"]
        .agg(first="first", nunique="nunique")
        .reset_index()
    )
    inconsistent = patient_outcomes[patient_outcomes["nunique"] != 1]
    if not inconsistent.empty:
        raise ValueError(
            "Outcome_Label is inconsistent across rows for these patients: "
            + ", ".join(inconsistent["Patient_ID"].astype(str).tolist()[:10])
        )
    patient_df = patient_outcomes[["Patient_ID", "first"]].rename(
        columns={"Patient_ID": "patient_id", "first": "outcome_label"}
    )
    patient_df["outcome_label"] = patient_df["outcome_label"].astype(int)
    patient_df = patient_df.sort_values("patient_id").reset_index(drop=True)

    counts = patient_df["outcome_label"].value_counts().to_dict()
    if set(counts) != {0, 1}:
        raise ValueError(
            "The dataset must contain both outcome classes (0=Good, 1=Poor)."
        )

    test_patients, pool_patients = stratified_holdout(
        patient_df,
        test_fraction=holdout_fraction,
        seed=seed,
    )
    outcome_by_id = patient_df.set_index("patient_id")["outcome_label"]
    pool_outcomes = outcome_by_id.loc[pool_patients].to_numpy(dtype=int)
    folds = stratified_kfold_patients(
        pool_patients,
        pool_outcomes,
        n_splits=n_folds,
        seed=seed,
    )

    val_ids = np.concatenate([fold.val for fold in folds])
    if len(val_ids) != len(np.unique(val_ids)):
        raise RuntimeError("A patient appears in more than one validation fold.")
    if set(val_ids) != set(pool_patients):
        raise RuntimeError("Validation folds do not cover the full CV pool.")
    for fold in folds:
        if set(fold.train) & set(fold.val):
            raise RuntimeError(f"Patient leakage detected in fold {fold.number}.")

    return CVPlan(
        seed=seed,
        test_fraction=holdout_fraction,
        n_splits=n_folds,
        test_patients=test_patients,
        cv_pool_patients=pool_patients,
        folds=folds,
    ), patient_df


def make_fully_connected_graph(n_nodes: int):
    source, target = np.meshgrid(
        np.arange(n_nodes, dtype=np.int64),
        np.arange(n_nodes, dtype=np.int64),
        indexing="ij",
    )
    edge_index = np.vstack([source.ravel(), target.ravel()])
    edge_weight = np.ones(edge_index.shape[1], dtype=np.float32)
    return edge_index, edge_weight


def build_graphs(plan: CVPlan, modality: str, graph_mode: str, jobs: int,
                 n_nodes: int):
    graph_keys = [fold.number for fold in plan.folds] + ["holdout"]
    if graph_mode == "fully_connected":
        graph = make_fully_connected_graph(n_nodes)
        return {key: graph for key in graph_keys}, None

    all_patients = plan_patients(plan)
    signal_dir = _active_signal_dir()
    missing_npz = [
        pid for pid in all_patients
        if not (signal_dir / f"ICARE_{pid}.npz").exists()
    ]
    if missing_npz:
        raise FileNotFoundError(
            "The TE graph requires cleaned raw-signal files in "
            f"{signal_dir}. Missing examples: {missing_npz[:10]}. "
            "Use --graph fully_connected only if you intentionally want a "
            "non-TE GAT based solely on the feature table."
        )

    store = TransferEntropyStore()
    LOG.info("Precomputing/loading TE matrices for %d patients...", len(all_patients))
    store.precompute(all_patients, jobs=jobs)
    graphs = build_fold_graphs(
        store,
        plan,
        topology=DEFAULT_TOPOLOGY,
        modality=modality,
    )
    return graphs, store


def make_model(nfm) -> GATv2Model:
    return GATv2Model(
        in_channels=nfm.n_features_per_node,
        **DEFAULT_MODEL_CONFIG,
    )


def predict_patient_level(model, nfm, data_list, clip_indices, device,
                          batch_size: int):
    selected = [data_list[int(i)] for i in clip_indices]
    loader = PyGDataLoader(selected, batch_size=batch_size, shuffle=False)
    clip_probabilities = []
    model.eval()
    with torch.no_grad():
        for batch in loader:
            probabilities = model(
                batch.x.to(device),
                batch.edge_index.to(device),
                batch.edge_weight.to(device),
                batch.batch.to(device),
            )
            clip_probabilities.extend(probabilities.detach().cpu().numpy().tolist())

    clip_meta = pd.DataFrame({
        "patient_id": np.asarray(nfm.patient_ids)[clip_indices].astype(str),
        "outcome": np.asarray(nfm.labels)[clip_indices].astype(int),
    })
    patient_ids, labels, patient_probs = patient_level_probs(
        clip_meta, np.asarray(clip_probabilities, dtype=float)
    )
    metrics = compute_metrics(labels, patient_probs)
    return metrics, patient_ids.astype(str), labels, patient_probs


def save_npz(path: Path, patient_ids, labels, probabilities):
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        patient_id=np.asarray(patient_ids, dtype=str),
        outcome=np.asarray(labels, dtype=np.int64),
        prob=np.asarray(probabilities, dtype=np.float64),
    )


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, 'rb') as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b''):
            digest.update(chunk)
    return digest.hexdigest()


def _write_json_atomic(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=str(path.parent), prefix=path.name + '.',
                               suffix='.tmp')
    try:
        with os.fdopen(fd, 'w', encoding='utf-8') as handle:
            json.dump(payload, handle, indent=2)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def _save_fold_val_atomic(path: Path, fold_number, patient_ids, labels,
                          probabilities) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=str(path.parent), prefix=path.name + '.',
                               suffix='.tmp')
    try:
        with os.fdopen(fd, 'wb') as handle:
            np.savez_compressed(
                handle,
                patient_id=np.asarray(patient_ids, dtype=str),
                outcome=np.asarray(labels, dtype=np.int64),
                prob=np.asarray(probabilities, dtype=np.float64),
                fold=np.full(len(patient_ids), int(fold_number), dtype=np.int64),
            )
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def _fold_paths(seed: int, fold_number: int):
    return {
        'history': REPORTS_DIR / f'gat_default_fold{fold_number}_history_s{seed}.json',
        'model': MODELS_DIR / f'gat_default_eeg_ecg_fold{fold_number:02d}_s{seed}.pt',
        'val': PREDICTIONS_DIR / f'gat_default_fold{fold_number}_val_s{seed}.npz',
        'checkpoint': REPORTS_DIR / f'gat_default_fold{fold_number}_checkpoint_s{seed}.json',
    }


def _read_history(history_path: Path):
    try:
        payload = json.loads(history_path.read_text(encoding='utf-8'))
        rows = payload['history']
        best_epoch = int(payload['best_epoch'])
        best_auc = float(payload['best_auc'])
        epochs_run = int(payload['epochs_run'])
        if (not isinstance(rows, list) or not rows
                or epochs_run != len(rows)
                or not np.isfinite(best_auc)
                or best_epoch < 1 or best_epoch > epochs_run):
            raise ValueError('invalid history fields')
        aucs = [float(row['auc']) for row in rows]
        if not all(np.isfinite(a) for a in aucs):
            raise ValueError('non-finite history AUC')
        if abs(max(aucs) - best_auc) > 1e-9:
            raise ValueError('history best AUC mismatch')
        return best_epoch, best_auc, epochs_run
    except Exception as exc:
        raise SystemExit(f'invalid default GAT fold history {history_path}: '
                         f'{exc}; refusing to overwrite') from exc


def _validate_val_arrays(val_path: Path, fold, nfm):
    expected_ids = {str(p) for p in fold.val}
    try:
        with np.load(val_path) as data:
            if not {'patient_id', 'outcome', 'prob', 'fold'} <= set(data.files):
                raise ValueError('missing required arrays')
            pids = data['patient_id'].astype(str)
            labels = data['outcome'].astype(int)
            probs = data['prob'].astype(float)
            folds = data['fold'].astype(int)
        if (len(pids) != len(expected_ids)
                or set(pids.tolist()) != expected_ids
                or len(labels) != len(pids) or len(probs) != len(pids)
                or not np.isfinite(probs).all()
                or set(folds.tolist()) != {int(fold.number)}):
            raise ValueError('patient/fold coverage or probabilities invalid')
        label_map = {str(pid): int(lab) for pid, lab in
                     zip(np.asarray(nfm.patient_ids), np.asarray(nfm.labels))}
        if any(int(lab) != label_map[str(pid)]
               for pid, lab in zip(pids, labels)):
            raise ValueError('outcome labels mismatch feature matrix')
        metrics = compute_metrics(labels, probs)
        return pids, labels, probs, metrics
    except Exception as exc:
        raise SystemExit(f'invalid default GAT fold validation file {val_path}: '
                         f'{exc}; refusing to overwrite') from exc


def _save_fold_checkpoint(paths, seed, fold, fold_report, best_epoch,
                         best_auc, val_arrays):
    pids, labels, probs = val_arrays
    _save_fold_val_atomic(paths['val'], fold.number, pids, labels, probs)
    payload = {
        'schema': 1,
        'seed': int(seed),
        'fold': int(fold.number),
        'n_train': int(len(fold.train)),
        'n_val': int(len(fold.val)),
        'best_epoch': int(best_epoch),
        'best_validation_auc': float(best_auc),
        'fold_report': fold_report,
        'sha256': {
            'history': _sha256_file(paths['history']),
            'model': _sha256_file(paths['model']),
            'val': _sha256_file(paths['val']),
        },
    }
    _write_json_atomic(paths['checkpoint'], payload)
    return payload


def _load_or_reconstruct_fold(paths, seed, fold, nfm, graph, device):
    history_exists = paths['history'].is_file()
    model_exists = paths['model'].is_file()
    val_exists = paths['val'].is_file()
    ckpt_exists = paths['checkpoint'].is_file()
    if ckpt_exists:
        if not (history_exists and model_exists and val_exists):
            raise SystemExit(f'default GAT fold {fold.number} has checkpoint but '
                             'missing history/model/val artifact; refusing to '
                             'overwrite')
        try:
            ckpt = json.loads(paths['checkpoint'].read_text(encoding='utf-8'))
            if (ckpt.get('schema') != 1 or int(ckpt.get('seed')) != int(seed)
                    or int(ckpt.get('fold')) != int(fold.number)
                    or int(ckpt.get('n_train')) != len(fold.train)
                    or int(ckpt.get('n_val')) != len(fold.val)):
                raise ValueError('identity mismatch')
            stored = ckpt['sha256']
            for key in ('history', 'model', 'val'):
                if _sha256_file(paths[key]) != stored.get(key):
                    raise ValueError(f'{key} checksum mismatch')
            _pids, _labels, _probs, metrics = _validate_val_arrays(
                paths['val'], fold, nfm)
            best_auc = float(ckpt['best_validation_auc'])
            if not np.isfinite(best_auc) or abs(metrics['auc'] - best_auc) > 1e-9:
                raise ValueError('checkpoint AUC does not match val predictions')
            _read_history(paths['history'])
            return ckpt['fold_report'], (_pids, _labels, _probs), int(ckpt['best_epoch'])
        except SystemExit:
            raise
        except Exception as exc:
            raise SystemExit(f'invalid default GAT fold {fold.number} checkpoint: '
                             f'{exc}; refusing to overwrite') from exc
    if not history_exists and not model_exists and not val_exists:
        return None
    if not (history_exists and model_exists) or val_exists:
        raise SystemExit(f'default GAT fold {fold.number} has incomplete or '
                         'conflicting saved artifacts; refusing to overwrite')
    best_epoch, best_auc, _epochs = _read_history(paths['history'])
    try:
        state = torch.load(paths['model'], map_location=device)
        model = make_model(nfm).to(device)
        model.load_state_dict(state)
        edge_index, edge_weight = graph
        data_list = build_gat_data_list(nfm, edge_index, edge_weight)
        val_indices = np.flatnonzero(np.isin(nfm.patient_ids, np.asarray(fold.val)))
        metrics, v_pids, v_labels, v_probs = predict_patient_level(
            model, nfm, data_list, val_indices, device,
            batch_size=BASELINE_TRAIN_CONFIG['batch_size'])
        if (not np.isfinite(metrics['auc'])
                or abs(float(metrics['auc']) - best_auc) > 1e-6):
            raise ValueError(f"saved model val AUC {metrics['auc']} != history "
                             f"best_auc {best_auc}")
        fold_report = {
            'fold': int(fold.number),
            'n_train_patients': int(len(fold.train)),
            'n_validation_patients': int(len(fold.val)),
            'best_validation_auc': float(best_auc),
            'best_epoch': int(best_epoch),
            'metrics': {k: (float(v) if np.isfinite(v) else None)
                        for k, v in metrics.items()},
            'model_path': str(paths['model']),
        }
        _save_fold_checkpoint(paths, seed, fold, fold_report, best_epoch,
                              best_auc, (v_pids, v_labels, v_probs))
        LOG.info('Reconstructed fold %d from saved model/history: AUC=%.4f '
                 '(best epoch %d).', fold.number, metrics['auc'], best_epoch)
        return fold_report, (v_pids, v_labels, v_probs), best_epoch
    except SystemExit:
        raise
    except Exception as exc:
        raise SystemExit(f'failed to reconstruct default GAT fold {fold.number} '
                         f'from saved model/history: {exc}; refusing to '
                         'overwrite') from exc


def assert_holdout_matches_reference(plan: CVPlan, reference_path: Path) -> None:
    if not reference_path.exists():
        raise FileNotFoundError(
            "The optimized arm's holdout predictions are missing, so the default "
            f"arm cannot be shown to share its split: {reference_path}"
        )
    reference = np.load(reference_path)
    reference_ids = {str(pid).zfill(4) for pid in reference["patient_id"]}
    run_ids = {str(pid).zfill(4) for pid in plan.test_patients}
    if reference_ids != run_ids:
        only_reference = sorted(reference_ids - run_ids)[:5]
        only_run = sorted(run_ids - reference_ids)[:5]
        raise RuntimeError(
            "Holdout mismatch against the optimized arm: "
            f"{len(reference_ids)} reference patients, {len(run_ids)} in this run; "
            f"only in reference {only_reference}, only in this run {only_run}. "
            "The default arm must share the optimized arm's split."
        )
    LOG.info(
        "Holdout verified identical to the optimized arm: %d patients.",
        len(run_ids),
    )


def run_repeated_cv(store, nfm, patient_meta: pd.DataFrame, seed: int, device):
    import repeated_cv
    from graph.fold_graphs import graph_for, node_indices

    rep = repeated_cv.build_repeated_plan(
        patient_meta["patient_id"],
        patient_meta["outcome_label"],
        n_repeats=5,
        n_splits=5,
        seed=int(seed),
    )
    idx = node_indices("eeg_ecg")
    n_nodes = len(idx)
    fold_aucs = []
    for n, fold in enumerate(rep.folds):
        te = store.aggregate(fold.train.tolist())[np.ix_(idx, idx)]
        edge_index, edge_weight = graph_for(te, DEFAULT_TOPOLOGY, n_nodes)
        fold_config = dict(BASELINE_TRAIN_CONFIG)
        fold_config["sampler_seed"] = int(seed) + 1000 * n
        set_seed(int(seed) + 1000 * n)
        model = make_model(nfm)
        result = fit(
            model,
            nfm,
            fold,
            edge_index,
            edge_weight,
            config=fold_config,
            device=device,
            history_path=REPORTS_DIR / (
                f"repeated_cv_default_fold{n}_history_s{seed}.json"
            ),
        )
        fold_aucs.append(float(result.metrics.get("auc")))
        LOG.info("repeated CV repeat %d fold %d val AUC %.4f",
                 fold.repeat, fold.number, fold_aucs[-1])
    agg = repeated_cv.aggregate_auc(rep, fold_aucs)
    payload = {
        "model": "gat_default",
        "modality": "eeg_ecg",
        "seed": int(seed),
        "n_repeats": rep.n_repeats,
        "n_splits": rep.n_splits,
        "n_folds": agg["n_folds"],
        "n_patients": int(len(rep.patients)),
        "mean_auc": agg["mean_auc"],
        "sd_across_repeats": agg["sd_across_repeats"],
        "sd_across_folds": agg["sd_across_folds"],
        "repeat_means": agg["repeat_means"],
        "fold_aucs": fold_aucs,
        "config": dict(DEFAULT_MODEL_CONFIG),
        "train_config": dict(BASELINE_TRAIN_CONFIG),
        "selection": "none (frozen defaults)",
    }
    ensure_dirs()
    path = REPORTS_DIR / f"repeated_cv_default_s{seed}.json"
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    LOG.info("repeated CV written: %s mean AUC %.4f (SD repeats %.4f, folds %.4f)",
             path.name, payload["mean_auc"], payload["sd_across_repeats"],
             payload["sd_across_folds"])
    return payload


def train_final_model(nfm, plan: CVPlan, holdout_graph, best_epochs,
                      seed: int, device):
    final_epochs = max(1, int(round(float(np.median(best_epochs)))))
    LOG.info("Final refit: %d epochs (median best epoch across CV folds).", final_epochs)

    edge_index, edge_weight = holdout_graph
    data_list = build_gat_data_list(nfm, edge_index, edge_weight)
    train_indices = np.flatnonzero(
        np.isin(nfm.patient_ids, np.asarray(plan.cv_pool_patients))
    )
    train_loader, _ = make_loaders(
        data_list,
        train_indices,
        np.asarray([], dtype=np.int64),
        batch_size=BASELINE_TRAIN_CONFIG["batch_size"],
        sampler_seed=seed + 999_999,
        num_workers=BASELINE_TRAIN_CONFIG["num_workers"],
    )

    set_seed(seed + 999_999)
    model = make_model(nfm).to(device)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=BASELINE_TRAIN_CONFIG["lr"],
        weight_decay=BASELINE_TRAIN_CONFIG["weight_decay"],
    )
    generator = torch.Generator(device=device)
    generator.manual_seed(seed + 999_999)

    for epoch in range(1, final_epochs + 1):
        loss = train_epoch(
            model,
            train_loader,
            optimizer,
            device,
            mask_aug_prob=BASELINE_TRAIN_CONFIG["artificial_mask_prob"],
            generator=generator,
            pos_weight=BASELINE_TRAIN_CONFIG["pos_weight"],
            label_smoothing=BASELINE_TRAIN_CONFIG["label_smoothing"],
            dropedge_p=BASELINE_TRAIN_CONFIG["dropedge_p"],
            focal_gamma=BASELINE_TRAIN_CONFIG["focal_gamma"],
        )
        LOG.info("final refit epoch %3d/%d | loss %.5f", epoch, final_epochs, loss)

    return model, final_epochs


def run(args):
    log_path = configure_run_logging(args.seed)
    run_started = time.perf_counter()
    LOG.info("=" * 72)
    LOG.info("DEFAULT MULTIMODAL GAT RUN STARTED (NO HYPERPARAMETER SEARCH)")
    LOG.info("Detailed log file: %s", log_path)
    LOG.info("Feature table: %s", args.table)
    LOG.info("Windows: %s | graph: %s | folds: %d | holdout: %.0f%%",
             args.windows, args.graph, args.folds, args.holdout_fraction * 100)
    LOG.info("Seed: %d | requested device: %s", args.seed, args.device)
    set_seed(args.seed)
    device = torch.device(
        "cuda" if args.device == "auto" and torch.cuda.is_available()
        else "cpu" if args.device == "auto"
        else args.device
    )
    LOG.info("Device selected: %s", device)
    LOG.info("Python: %s | PyTorch: %s | CUDA available: %s",
             sys.version.split()[0], torch.__version__, torch.cuda.is_available())
    if device.type == "cuda":
        LOG.info("GPU: %s", torch.cuda.get_device_name(device))
    LOG.info("[1/7] Loading and validating the feature table...")
    stage_started = time.perf_counter()
    df, validity = load_feature_table(args.table)
    if args.windows == "early":
        df = df[df["Window"].eq("early")].copy()
        validity = validity[validity["Window"].eq("early")].copy()
    elif args.windows == "late":
        df = df[df["Window"].eq("late")].copy()
        validity = validity[validity["Window"].eq("late")].copy()
    df = df.sort_values(["Patient_ID", "Window", "Clip"]).reset_index(drop=True)
    validity = validity.sort_values(["Patient_ID", "Window", "Clip"]).reset_index(drop=True)

    if df.empty:
        raise ValueError(f"No rows remain after applying --windows {args.windows}.")

    patient_counts = df.groupby("Patient_ID").size()
    LOG.info(
        "Loaded %d clip rows from %d patients (%d good / %d poor patients).",
        len(df),
        df["Patient_ID"].nunique(),
        int(df.groupby("Patient_ID")["Outcome_Label"].first().eq(0).sum()),
        int(df.groupby("Patient_ID")["Outcome_Label"].first().eq(1).sum()),
    )
    LOG.info("Clip rows per patient: min=%d, median=%.1f, max=%d",
             int(patient_counts.min()), float(patient_counts.median()),
             int(patient_counts.max()))
    LOG.info("Feature table ready in %.1f seconds.",
             time.perf_counter() - stage_started)

    LOG.info("[2/7] Building the 20-node EEG/ECG feature matrix...")
    stage_started = time.perf_counter()
    nfm = build_node_features(
        df,
        modality="eeg_ecg",
        validity=validity,
        relative=True,
        delta_features=False,
    )
    if nfm.n_nodes != 20 or nfm.n_features_per_node != 8:
        raise RuntimeError(
            f"Unexpected GAT input shape: nodes={nfm.n_nodes}, "
            f"features/node={nfm.n_features_per_node}; expected 20 and 8."
        )
    LOG.info("GAT input matrix: %s (clips, nodes, features)", nfm.node_features().shape)
    LOG.info("Node-feature construction completed in %.1f seconds.",
             time.perf_counter() - stage_started)

    LOG.info("[3/7] Creating stratified patient-level holdout and CV folds...")
    stage_started = time.perf_counter()
    plan, patient_df = make_patient_cv_plan(
        df,
        holdout_fraction=args.holdout_fraction,
        n_folds=args.folds,
        seed=args.seed,
    )
    LOG.info(
        "Patient split: development=%d, untouched holdout=%d, folds=%d.",
        len(plan.cv_pool_patients), len(plan.test_patients), len(plan.folds)
    )
    LOG.info("Patient split completed in %.1f seconds.",
             time.perf_counter() - stage_started)
    assert_holdout_matches_reference(
        plan,
        PREDICTIONS_DIR / f"holdout_gat_eeg_ecg_s{args.seed}.npz",
    )

    LOG.info("[4/7] Preparing graph connectivity (%s)...", args.graph.upper())
    LOG.info("For TE, cached patient matrices are reused; uncached patients are computed now.")
    stage_started = time.perf_counter()
    graphs, store = build_graphs(
        plan,
        modality="eeg_ecg",
        graph_mode=args.graph,
        jobs=args.jobs,
        n_nodes=nfm.n_nodes,
    )
    LOG.info("Graph preparation completed in %.1f seconds.",
             time.perf_counter() - stage_started)

    model_config = {
        "model": "GATv2Model",
        "modality": "eeg_ecg",
        "node_count": nfm.n_nodes,
        "features_per_node": nfm.n_features_per_node,
        **DEFAULT_MODEL_CONFIG,
    }
    config_report = {
        "experiment": "default_gat_no_hpo",
        "seed": args.seed,
        "table": str(args.table.resolve()),
        "windows": args.windows,
        "graph_mode": args.graph,
        "topology": DEFAULT_TOPOLOGY if args.graph == "te" else "fully_connected_unit_weight",
        "model_config": model_config,
        "training_config": BASELINE_TRAIN_CONFIG,
        "holdout_fraction": args.holdout_fraction,
        "n_folds": args.folds,
        "n_patients": int(df["Patient_ID"].nunique()),
        "n_clip_rows": int(len(df)),
    }

    LOG.info("[5/7] Starting %d-fold patient-level cross-validation.", plan.n_splits)
    LOG.info("Each epoch will report training loss, validation AUC/AUPRC, best epoch, and early-stopping patience.")
    fold_reports = []
    validation_parts = []
    best_epochs = []
    resume = bool(getattr(args, 'resume', False))
    for fold in plan.folds:
        fold_paths = _fold_paths(args.seed, fold.number)
        if not resume and any(p.exists() for p in fold_paths.values()):
            raise SystemExit(
                f'default GAT fold {fold.number} artifacts already exist; '
                'refusing to overwrite (pass --resume for validated resume)')
        restored = (_load_or_reconstruct_fold(
            fold_paths, args.seed, fold, nfm, graphs[fold.number], device)
            if resume else None)
        if restored is not None:
            fold_report, (val_pids, val_labels, val_probs), best_epoch = restored
            fold_reports.append(fold_report)
            validation_parts.append((val_pids, val_labels, val_probs))
            best_epochs.append(best_epoch)
            LOG.info('Fold %d restored from checkpoint: AUC=%.4f '
                     '(best epoch %d).', fold.number,
                     fold_report['best_validation_auc'], best_epoch)
            continue
        LOG.info("\n========== DEFAULT GAT | FOLD %d/%d ==========",
                 fold.number, plan.n_splits)
        fold_started = time.perf_counter()
        train_clip_count = int(np.isin(nfm.patient_ids, fold.train).sum())
        val_clip_count = int(np.isin(nfm.patient_ids, fold.val).sum())
        LOG.info("Fold %d data: %d train patients / %d validation patients; %d train clips / %d validation clips.",
                 fold.number, len(fold.train), len(fold.val),
                 train_clip_count, val_clip_count)
        LOG.info("Fold %d: constructing clip graphs and initializing the model...", fold.number)
        edge_index, edge_weight = graphs[fold.number]
        data_list = build_gat_data_list(nfm, edge_index, edge_weight)

        fold_seed = args.seed + 1000 * fold.number
        set_seed(fold_seed)
        model = make_model(nfm)
        train_config = dict(BASELINE_TRAIN_CONFIG)
        train_config["sampler_seed"] = fold_seed

        result = fit(
            model,
            nfm,
            fold,
            edge_index,
            edge_weight,
            config=train_config,
            device=device,
            data_list=data_list,
            history_path=REPORTS_DIR / f"gat_default_fold{fold.number}_history_s{args.seed}.json",
        )

        val_indices = np.flatnonzero(np.isin(nfm.patient_ids, fold.val))
        val_metrics, val_pids, val_labels, val_probs = predict_patient_level(
            result.model,
            nfm,
            data_list,
            val_indices,
            device,
            batch_size=BASELINE_TRAIN_CONFIG["batch_size"],
        )
        validation_parts.append((val_pids, val_labels, val_probs))
        best_epochs.append(int(result.best_epoch))

        model_path = MODELS_DIR / (
            f"gat_default_eeg_ecg_fold{fold.number:02d}_s{args.seed}.pt"
        )
        model_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(result.best_state, model_path)

        fold_report = {
            "fold": int(fold.number),
            "n_train_patients": int(len(fold.train)),
            "n_validation_patients": int(len(fold.val)),
            "best_validation_auc": float(result.best_auc),
            "best_epoch": int(result.best_epoch),
            "metrics": {k: (float(v) if np.isfinite(v) else None)
                        for k, v in val_metrics.items()},
            "model_path": str(model_path),
        }
        _save_fold_checkpoint(fold_paths, args.seed, fold, fold_report,
                              int(result.best_epoch), float(result.best_auc),
                              (val_pids, val_labels, val_probs))
        fold_reports.append(fold_report)
        LOG.info("Fold %d patient-level AUC=%.4f; best epoch=%d; completed in %.1f seconds.",
                 fold.number, val_metrics["auc"], result.best_epoch,
                 time.perf_counter() - fold_started)

    LOG.info("[6/7] Combining out-of-fold predictions and refitting the final model...")
    LOG.info("Cross-validation completed. Best epochs by fold: %s", best_epochs)

    oof_ids = np.concatenate([part[0] for part in validation_parts]).astype(str)
    oof_labels = np.concatenate([part[1] for part in validation_parts]).astype(int)
    oof_probs = np.concatenate([part[2] for part in validation_parts]).astype(float)
    if len(np.unique(oof_ids)) != len(plan.cv_pool_patients):
        raise RuntimeError("OOF output does not contain exactly one prediction per development patient.")
    order = np.argsort(oof_ids)
    oof_ids, oof_labels, oof_probs = oof_ids[order], oof_labels[order], oof_probs[order]
    oof_metrics = compute_metrics(oof_labels, oof_probs)

    final_model_path = MODELS_DIR / f"gat_default_eeg_ecg_final_s{args.seed}.pt"
    holdout_path = PREDICTIONS_DIR / f"holdout_default_gat_eeg_ecg_s{args.seed}.npz"
    oof_path = PREDICTIONS_DIR / f"oof_default_gat_eeg_ecg_s{args.seed}.npz"
    report_path = REPORTS_DIR / f"default_gat_eeg_ecg_s{args.seed}.json"
    final_outputs = [final_model_path, holdout_path, oof_path, report_path]
    if args.repeated_cv:
        final_outputs.append(REPORTS_DIR / f"repeated_cv_default_s{args.seed}.json")
        final_outputs.extend(
            REPORTS_DIR / f"repeated_cv_default_fold{n}_history_s{args.seed}.json"
            for n in range(25))
    existing_final = [p for p in final_outputs if p.exists()]
    if existing_final:
        raise SystemExit(
            'refusing to overwrite existing default GAT final artifact(s): '
            + ', '.join(str(p) for p in existing_final))
    save_npz(oof_path, oof_ids, oof_labels, oof_probs)

    LOG.info("Starting final refit on all development-pool patients. The holdout remains untouched.")
    final_refit_started = time.perf_counter()
    final_model, final_epochs = train_final_model(
        nfm,
        plan,
        graphs["holdout"],
        best_epochs,
        seed=args.seed,
        device=device,
    )
    LOG.info("Final model refit completed in %.1f seconds.",
             time.perf_counter() - final_refit_started)
    final_model_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(final_model.state_dict(), final_model_path)

    LOG.info("[7/7] Evaluating the untouched patient holdout for the first time...")
    test_indices = np.flatnonzero(
        np.isin(nfm.patient_ids, np.asarray(plan.test_patients))
    )
    holdout_data = build_gat_data_list(nfm, *graphs["holdout"])
    test_metrics, test_pids, test_labels, test_probs = predict_patient_level(
        final_model,
        nfm,
        holdout_data,
        test_indices,
        device,
        batch_size=BASELINE_TRAIN_CONFIG["batch_size"],
    )
    save_npz(holdout_path, test_pids, test_labels, test_probs)

    report = {
        **config_report,
        "final_refit_epochs": int(final_epochs),
        "folds": fold_reports,
        "oof_metrics": {k: (float(v) if np.isfinite(v) else None)
                        for k, v in oof_metrics.items()},
        "holdout_metrics": {k: (float(v) if np.isfinite(v) else None)
                            for k, v in test_metrics.items()},
        "artifacts": {
            "oof_predictions": str(oof_path),
            "holdout_predictions": str(holdout_path),
            "final_model": str(final_model_path),
        },
        "note": (
            "No hyperparameter optimization was performed. All GAT and "
            "training settings were fixed to the repository defaults."
        ),
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)

    if args.repeated_cv:
        if store is None:
            LOG.warning(
                "--repeated-cv needs the TE store; skipped for --graph %s.",
                args.graph,
            )
        else:
            LOG.info("[+1] Repeated 5x5 stratified CV over all scored patients...")
            report["repeated_cv"] = run_repeated_cv(
                store, nfm, patient_df, seed=int(args.seed), device=device
            )

    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    LOG.info("\n========== DEFAULT GAT COMPLETE ==========")
    LOG.info("OOF CV AUC: %.4f", oof_metrics["auc"])
    LOG.info("Untouched holdout AUC: %.4f", test_metrics["auc"])
    LOG.info("OOF predictions: %s", oof_path)
    LOG.info("Holdout predictions: %s", holdout_path)
    LOG.info("Report: %s", report_path)
    LOG.info("Model: %s", final_model_path)
    LOG.info("Total runtime: %.1f minutes.",
             (time.perf_counter() - run_started) / 60.0)
    LOG.info("Detailed log saved to: %s", log_path)
    return report


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Train the fixed-default multimodal GAT; no HPO is run."
    )
    parser.add_argument(
        "--table",
        type=Path,
        default=PARQUET_FILE,
        help=f"Input feature table (.parquet or .csv); default: {PARQUET_FILE}",
    )
    parser.add_argument(
        "--windows",
        choices=("all", "early", "late"),
        default="all",
        help="Use all rows, only early rows, or only late rows (default: all).",
    )
    parser.add_argument(
        "--graph",
        choices=("te", "fully_connected"),
        default="te",
        help="Use fold-specific Transfer Entropy graphs (default) or an all-to-all graph.",
    )
    parser.add_argument("--folds", type=int, default=10,
                        help="Number of patient-level CV folds (default: 10).")
    parser.add_argument("--holdout-fraction", type=float, default=0.20,
                        help="Final untouched patient holdout fraction (default: 0.20).")
    parser.add_argument("--jobs", type=int, default=4,
                        help="Parallel workers for TE precomputation (default: 4).")
    parser.add_argument("--resume", action="store_true",
                        help="Validate saved per-fold checkpoints and continue "
                             "from the first missing fold; refuse invalid state")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--repeated-cv",
        action="store_true",
        help="Also run the 5x5 repeated stratified CV used for the proposed "
             "model's stability result. Frozen defaults, no search.",
    )
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    return parser.parse_args(argv)


if __name__ == "__main__":
    try:
        run(parse_args())
    except KeyboardInterrupt:
        print("\n[STOPPED] Training was interrupted by the user (Ctrl+C).", flush=True)
        raise
    except Exception:
        logging.getLogger("default_gat").exception(
            "Training failed. The traceback below identifies the failing stage."
        )
        raise
