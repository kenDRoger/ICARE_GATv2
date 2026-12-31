import logging
from pathlib import Path

import numpy as np

from paths import SIGNAL_DIR as _SOURCE_SIGNAL_DIR

PROCESSED_DIR = _SOURCE_SIGNAL_DIR

log = logging.getLogger('icare_model.dataset')

WINDOW_SECONDS = 10


def clip_windows_for(patient_id, fs=256, processed_dir=None,
                     include_late=False):
    root = Path(processed_dir) if processed_dir is not None else PROCESSED_DIR

    def _bounds(path):
        with np.load(path) as data:
            n_samples = int(data['eeg_clean'].shape[1])
        step = fs * WINDOW_SECONDS
        return [(s, s + step) for s in range(0, (n_samples // step) * step, step)]

    all_bounds = _bounds(root / f'ICARE_{patient_id}.npz')
    if include_late:
        late_path = root / f'ICARE_{patient_id}_late.npz'
        if late_path.exists():
            all_bounds += _bounds(late_path)
        else:
            log.warning(f"No late npz for patient {patient_id} — "
                        f"contributing early windows only")
    return all_bounds



def make_gat_data_list(nfm, edge_index, edge_weight):
    try:
        from torch_geometric.data import Data
    except ImportError as exc:  # pragma: no cover
        raise ImportError('torch_geometric is required for the GAT (' + str(exc) + ')')

    x = nfm.node_features()
    edge_index_t = np.ascontiguousarray(edge_index)
    edge_weight_t = np.ascontiguousarray(edge_weight)

    data_list = []
    for i in range(nfm.n_clips):
        data = Data(
            x=torch_float(x[i]),
            y=torch_float(np.asarray([nfm.labels[i]], dtype=np.float32)),
            edge_index=torch_long(edge_index_t),
            edge_weight=torch_float(edge_weight_t),
        )
        data.patient_id = nfm.patient_ids[i]
        data.clip = nfm.clip_ids[i]
        data_list.append(data)
    return data_list



def torch_float(arr):
    import torch
    return torch.as_tensor(np.asarray(arr, dtype=np.float32))


def torch_long(arr):
    import torch
    return torch.as_tensor(np.asarray(arr, dtype=np.int64))


class SignalClipDataset:
    def __init__(self, rows, labels, modality='eeg', mask_concat=False, scaler=None):
        self.rows = rows
        self.labels = np.asarray(labels, dtype=np.int64)
        self.modality = modality
        self.mask_concat = mask_concat
        self.scaler = scaler
        self._store = {}

    def __len__(self):
        return len(self.rows)

    def _late_path(self, patient_id):
        return PROCESSED_DIR / f'ICARE_{patient_id}_late.npz'

    def _load_patient(self, patient_id, late=False):
        key = (patient_id, late)
        cached = self._store.get(key)
        if cached is not None:
            return cached
        if late:
            path = self._late_path(patient_id)
            if not path.exists():
                raise FileNotFoundError(
                    f"No late npz for patient {patient_id} at {path}")
        else:
            path = PROCESSED_DIR / f'ICARE_{patient_id}.npz'
        with np.load(path) as d:
            eeg = d['eeg_clean'].astype(np.float32)
            ecg = d['ecg_clean'].astype(np.float32)
            mask = (d['missing_mask'].astype(np.float32)
                    if self.mask_concat else None)
            fs = int(d['sampling_rate'][0])
        self._store[key] = (eeg, ecg, mask, fs)
        return self._store[key]

    def _window(self, patient_id, clip_index):
        early = self._load_patient(patient_id, late=False)
        step = early[3] * WINDOW_SECONDS
        n_early = int(early[0].shape[1]) // step
        late = clip_index >= n_early

        if late:
            k = clip_index - n_early
            late_src = self._load_patient(patient_id, late=True)
            n_late = int(late_src[0].shape[1]) // step
            if k >= n_late:
                raise IndexError(
                    f"clip_index {clip_index} beyond {n_early + n_late} "
                    f"windows for patient {patient_id}")
            eeg, ecg, mask, fs = late_src
            start, end = k * step, (k + 1) * step
            clip_index = k
        else:
            if clip_index >= n_early:
                raise IndexError(
                    f"clip_index {clip_index} beyond {n_early} "
                    f"early windows for patient {patient_id}")
            eeg, ecg, mask, fs = early
            start, end = clip_index * step, (clip_index + 1) * step

        if self.modality == 'eeg':
            sig = eeg[:, start:end]
            msk = mask[:19, start:end] if self.mask_concat else None
        elif self.modality == 'ecg':
            sig = ecg[:, start:end]
            msk = mask[19:20, start:end] if self.mask_concat else None
        else:
            sig = np.concatenate([eeg[:, start:end], ecg[:, start:end]], axis=0)
            msk = mask[:, start:end] if self.mask_concat else None

        if self.mask_concat:
            sig = np.concatenate([sig, msk], axis=0)

        if self.scaler is not None:
            mean, std = self.scaler
            std = np.where(std < 1e-8, 1.0, std)
            n_sig = sig.shape[0] // 2 if self.mask_concat else sig.shape[0]
            sig[:n_sig] = (sig[:n_sig] - mean[:n_sig, None]) / std[:n_sig, None]
            if self.mask_concat:
                sig[n_sig:] = msk
        return sig.astype(np.float32)

    def __getitem__(self, idx):
        patient_id, clip_index = self.rows[idx]
        x = self._window(patient_id, int(clip_index))
        return torch_float(x), torch_float(np.asarray([self.labels[idx]], dtype=np.float32)), \
            patient_id, int(clip_index)


def fit_signal_scaler(dataset_provider, modality='eeg', mask_concat=False, sample=64):
    channels_expected = {'eeg': 19, 'ecg': 1, 'eeg_ecg': 20}[modality]
    if mask_concat:
        channels_expected *= 2

    sums = np.zeros(channels_expected, dtype=np.float64)
    sumsq = np.zeros(channels_expected, dtype=np.float64)
    counts = np.zeros(channels_expected, dtype=np.float64)

    for _ in range(min(sample, len(dataset_provider))):
        idx = np.random.randint(0, max(len(dataset_provider), 1))
        x, *_ = dataset_provider[idx]
        arr = x.numpy()
        valid = arr if not mask_concat else arr[: channels_expected // 2]
        sums += valid.sum(axis=1)
        sumsq += (valid ** 2).sum(axis=1)
        counts += valid.shape[1]

    mean = sums / np.maximum(counts, 1)
    var = sumsq / np.maximum(counts, 1) - mean ** 2
    std = np.sqrt(np.maximum(var, 0.0))
    return mean.astype(np.float32), std.astype(np.float32)