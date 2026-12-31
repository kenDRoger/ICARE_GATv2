import functools
import logging

import numpy as np
import pandas as pd

from paths import SIGNAL_DIR
from features.parquet_loader import (
    EEG_FEATURE_COLUMNS, REL_EEG_FEATURE_COLUMNS,
    HRV_FEATURE_COLUMNS, load_validity,
)

log = logging.getLogger('icare_model.node_features')

MODALITIES = ('eeg', 'ecg', 'eeg_ecg')

ECG_NODE_INDEX = 19

OBS_THRESHOLD = 0.5


class NodeFeatureMatrix:

    def __init__(self, x, mask, labels, patient_ids, clip_ids):
        self.x = x
        self.mask = mask
        self.labels = labels
        self.patient_ids = patient_ids
        self.clip_ids = clip_ids

    @property
    def n_clips(self):
        return self.labels.shape[0]

    @property
    def n_nodes(self):
        return self.x.shape[1]

    @property
    def n_features_per_node(self):
        return self.x.shape[2] * 2

    def node_features(self):
        return np.concatenate([self.x, self.mask], axis=2).astype(np.float32)

    def to_dataframe_like(self):
        feats = self.node_features().reshape(self.n_clips, -1)
        return pd.DataFrame(feats, columns=[
            f'n{i}_f{j}' for i in range(self.n_nodes)
            for j in range(self.n_features_per_node)
        ])


def _impute_late_hrv(df: pd.DataFrame):
    import features.parquet_loader as pl
    cols = pl.HRV_FEATURE_COLUMNS
    if not (df[cols].isna().any().any()):
        return df
    n_nan = int(df[cols].isna().sum().sum())
    filled = df.groupby('Patient_ID')[cols].transform(
        lambda s: s.fillna(s.median()))
    filled = filled.fillna(df[cols].median())
    out = df.copy()
    out[cols] = filled
    still = int(out[cols].isna().sum().sum())
    log.warning('late rows: imputed %d NaN HRV cells (patient median, '
                'global-pool fallback); %d remain (fully NaN pool)',
                n_nan, still)
    return out


def build_union_node_features(early_df: pd.DataFrame, late_frames,
                              modality='eeg', relative=True,
                              late_validity_frames=None, validity=None,
                              delta_features=False):
    late_parts = [f for f in late_frames.values() if f is not None and len(f)]
    if late_parts:
        late_df = (pd.concat(late_parts, ignore_index=True)
                   if len(late_parts) > 1 else late_parts[0].copy())
        late_df = _impute_late_hrv(late_df)
        df = pd.concat([early_df, late_df], ignore_index=True)
        df = df.sort_values(['Patient_ID', 'Clip'], kind='mergesort') \
            .reset_index(drop=True)
    else:
        df = early_df.copy()

    frames = []
    if validity is not None:
        frames.append(validity)
    for f in (late_validity_frames or {}).values():
        if f is not None and len(f):
            frames.append(f)
    if frames:
        validity = pd.concat(frames, ignore_index=True)

    return build_node_features(df, modality=modality, validity=validity,
                               relative=relative,
                               delta_features=delta_features)


def _npz_observed_ratios(npz_path):
    with np.load(npz_path) as data:
        mask = data['missing_mask']
        fs = int(data['sampling_rate'][0])
    samples_per_window = fs * 10
    n_windows = mask.shape[1] // samples_per_window
    return mask[:, :n_windows * samples_per_window].reshape(
        20, n_windows, samples_per_window
    ).mean(axis=2)


_npz_observed_ratios = functools.lru_cache(maxsize=1024)(
    _npz_observed_ratios)


def _masked_ratio_cache(df):
    cache = {}
    for pid in sorted(df['Patient_ID'].unique()):
        pair = {'early': None, 'late': None}
        for branch in ('early', 'late'):
            suffix = '' if branch == 'early' else '_late'
            npz_path = SIGNAL_DIR / f'ICARE_{pid}{suffix}.npz'
            if not npz_path.exists():
                if branch == 'early':
                    log.warning('No npz for patient %s; mask set to 1.0 (fully observed).', pid)
                continue
            pair[branch] = _npz_observed_ratios(str(npz_path))
        cache[pid] = (pair['early'], pair['late'])
    return cache


def build_training_nfm(sub: pd.DataFrame, modality='eeg', include_late=False,
                       validity: pd.DataFrame | None = None,
                       delta_features=False):
    if validity is None:
        import features.parquet_loader as pl
        validity = pl.load_validity()
    if not include_late and 'Window' in sub.columns:
        sub = sub[sub['Window'] != 'late']
    return build_node_features(sub, modality, validity=validity,
                               delta_features=delta_features)


def _delta_gain_per_patient(df, modality):
    n_clips = len(df)
    rel = df[REL_EEG_FEATURE_COLUMNS].to_numpy(np.float32).reshape(
        n_clips, 19, 4)
    ratios = _masked_ratio_cache(df)
    delta = np.zeros((n_clips, 19, 4), dtype=np.float32)
    delta_ok = np.zeros((n_clips, 19), dtype=np.float32)
    for i, pid in enumerate(df['Patient_ID'].values):
        win = (df['Window'].to_numpy() if 'Window' in df.columns
               else np.where(df['Clip'].to_numpy() > 30, 'late', 'early'))
        pid_ids = (df['Patient_ID'].values == pid)
        early_ids = pid_ids & (win != 'late')
        late_ids = pid_ids & (win == 'late')
        if not (early_ids.any() and late_ids.any()):
            continue
        early_r, late_r = ratios.get(pid, (None, None))
        if late_r is None:
            continue
        d = (rel[late_ids].mean(axis=0) - rel[early_ids].mean(axis=0))
        delta[i, :, :] = d
        ch_mask = late_r[:19]
        ok = (ch_mask[:19].max(axis=-1) >= OBS_THRESHOLD)
        delta_ok[i, :] = ok.astype(np.float32)
    return delta, delta_ok


def build_node_features(df: pd.DataFrame, modality='eeg',
                        validity: pd.DataFrame | None = None,
                        relative=True, delta_features=False):
    if modality not in MODALITIES:
        raise ValueError(f"modality must be one of {MODALITIES}, got {modality}")

    df = df.reset_index(drop=True)
    n_clips = len(df)

    if relative and REL_EEG_FEATURE_COLUMNS[0] in df.columns:
        eeg_feats = df[REL_EEG_FEATURE_COLUMNS].to_numpy(
            np.float32).reshape(n_clips, 19, 4)
    else:
        eeg_feats = df[EEG_FEATURE_COLUMNS].to_numpy(
            np.float32).reshape(n_clips, 19, 4)
    ecg_feats = df[HRV_FEATURE_COLUMNS].to_numpy(np.float32).reshape(n_clips, 1, 4)
    ecg_feats = np.log1p(ecg_feats)
    x_full = np.concatenate([eeg_feats, ecg_feats], axis=1)

    observed = np.ones((n_clips, 20), dtype=np.float32)
    ratios = _masked_ratio_cache(df)
    windows = (df['Window'].to_numpy() if 'Window' in df.columns
               else None)
    for row, (pid, clip) in enumerate(zip(df['Patient_ID'].to_numpy(),
                                          df['Clip'].to_numpy())):
        early_r, late_r = ratios.get(pid, (None, None))
        win = windows[row] if windows is not None else (
            'late' if int(clip) > 30 else 'early')
        if not 1 <= int(clip) <= 60:
            continue
        if win == 'late':
            r, widx = late_r, int(clip) - (31 if int(clip) > 30 else 1)
        else:
            r, widx = early_r, int(clip) - 1
        if r is None or widx >= r.shape[1]:
            continue
        observed[row, :19] = (r[:19, widx] >= OBS_THRESHOLD)

    eeg_bits = (observed[:, :19] >= OBS_THRESHOLD).astype(np.float32)
    eeg_mask = np.repeat(eeg_bits[:, :, None], 4, axis=2)

    hrva = np.ones((n_clips, 4), dtype=np.float32)
    if validity is not None:
        v = validity.reset_index(drop=True).copy()
        v['Patient_ID'] = v['Patient_ID'].astype(str).str.zfill(4)
        keys = ['Patient_ID', 'Clip']
        if 'Window' in df.columns and 'Window' in v.columns:
            keys.append('Window')
        merged = df[keys].merge(v, on=keys, how='left')
        hrva = merged[HRV_FEATURE_COLUMNS].fillna(True).to_numpy(np.float32)
    ecg_mask = hrva[:, None, :]

    mask_full = np.concatenate([eeg_mask, ecg_mask], axis=1)

    if delta_features:
        if modality == 'ecg':
            raise ValueError('--delta-features needs EEG nodes (eeg/eeg_ecg)')
        d, dok = _delta_gain_per_patient(df, modality)
        eeg_x = np.concatenate([x_full[:, :19, :], d], axis=2)
        ecg_x = np.concatenate([x_full[:, 19:20, :],
                                np.zeros((n_clips, 1, 4), np.float32)], axis=2)
        eeg_m = np.concatenate([mask_full[:, :19, :],
                                np.repeat(dok[:, :, None], 4, axis=2)],
                               axis=2)
        ecg_m = np.concatenate([mask_full[:, 19:20, :],
                                np.zeros((n_clips, 1, 4), np.float32)], axis=2)
        x_full = np.concatenate([eeg_x, ecg_x], axis=1)
        mask_full = np.concatenate([eeg_m, ecg_m], axis=1)

    if modality == 'eeg':
        x, mask = x_full[:, :19, :], mask_full[:, :19, :]
    elif modality == 'ecg':
        x, mask = x_full[:, 19:20, :], mask_full[:, 19:20, :]
    else:
        x, mask = x_full, mask_full

    return NodeFeatureMatrix(
        x=x,
        mask=mask,
        labels=df['Outcome_Label'].to_numpy(np.int64),
        patient_ids=df['Patient_ID'].to_numpy(),
        clip_ids=df['Clip'].to_numpy(np.int64),
    )