import json
import logging
import multiprocessing as mp
import os
import random
from pathlib import Path

import numpy as np

from paths import LOGS_DIR, ensure_dirs

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')

log = logging.getLogger('icare_model')


def mp_pool(jobs, worker, tasks, chunksize=1):
    ctx = mp.get_context('spawn')
    return ctx.Pool(processes=jobs)


def mp_map(jobs, worker, tasks, chunksize=1):
    ctx = mp.get_context('spawn')
    with ctx.Pool(processes=jobs) as pool:
        return pool.map(worker, tasks, chunksize=chunksize)


def setup_logging(level=logging.INFO):
    ensure_dirs()
    logging.basicConfig(
        level=level,
        format='%(asctime)s [%(levelname)s] %(name)s: %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S',
        handlers=[
            logging.FileHandler(LOGS_DIR / 'model_training.log', encoding='utf-8'),
            logging.StreamHandler(),
        ],
    )


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def save_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w', encoding='utf-8') as fh:
        json.dump(payload, fh, indent=2, default=str)


def patient_level_probs(clip_df, clip_probs):
    clip_df = clip_df.reset_index(drop=True)
    probs = np.asarray(clip_probs, dtype=float)
    clip_df = clip_df.assign(probs=probs)

    agg = clip_df.groupby('patient_id', as_index=False).agg(
        outcome=('outcome', 'first'),
        probs=('probs', 'mean'),
    )
    return agg['patient_id'].values, agg['outcome'].values.astype(int), agg['probs'].values


def compute_metrics(y_true, y_prob, threshold=0.5):
    from sklearn.metrics import (
        average_precision_score,
        balanced_accuracy_score,
        roc_auc_score,
    )

    y_true = np.asarray(y_true, dtype=int)
    y_prob = np.asarray(y_prob, dtype=float)

    metrics = {
        'auc': _safe_auc(y_true, y_prob, roc_auc_score),
        'auprc': _safe_auc(y_true, y_prob, average_precision_score),
    }

    if len(np.unique(y_true)) == 2:
        y_pred = (y_prob >= threshold).astype(int)
        cm = _confusion_matrix(y_true, y_pred)
        tp, fp, fn, tn = cm
        metrics['accuracy'] = float((tp + tn) / max(tp + tn + fp + fn, 1))
        metrics['balanced_accuracy'] = float(balanced_accuracy_score(y_true, y_pred))
        metrics['sensitivity'] = float(tp / max(tp + fn, 1))
        metrics['specificity'] = float(tn / max(tn + fp, 1))
        metrics['precision'] = float(tp / max(tp + fp, 1))
        metrics['recall'] = float(tp / max(tp + fn, 1))
        metrics['f1'] = float(2 * tp / max(2 * tp + fp + fn, 1))
    else:
        for key in ('accuracy', 'balanced_accuracy', 'sensitivity',
                    'specificity', 'precision', 'recall', 'f1'):
            metrics[key] = float('nan')

    return metrics


def _safe_auc(y_true, y_prob, scorer):
    try:
        return float(scorer(y_true, y_prob))
    except ValueError:
        return float('nan')


def _confusion_matrix(y_true, y_pred):
    tp = int(np.sum((y_pred == 1) & (y_true == 1)))
    fp = int(np.sum((y_pred == 1) & (y_true == 0)))
    fn = int(np.sum((y_pred == 0) & (y_true == 1)))
    tn = int(np.sum((y_pred == 0) & (y_true == 0)))
    return tp, fp, fn, tn