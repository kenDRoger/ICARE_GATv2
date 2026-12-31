from __future__ import annotations

import hashlib
import json
import logging
import re
from io import BytesIO
from pathlib import Path
from typing import Callable
import tempfile

import numpy as np
import pandas as pd
import torch
import wfdb

from data import preprocess as pp
from data import recording_qc as qc
from graph.adjacency import build_adjacency
from models.gat import GATv2Model
from notebook_features import extract_notebook_features

logger = logging.getLogger(__name__)

TARGET_FS = 256
REQUIRED_SECONDS = 5 * 60
WINDOW_SECONDS = 10
OBS_THRESHOLD = 0.5
HRV_COLUMNS = ["SDNN", "RMSSD", "LF", "HF"]
HRV_MEDIANS_PATH = Path(__file__).resolve().parent / "assets" / "hrv_reference_medians.json"
STANDARD_EEG_CHANNELS = [
    "Fp1", "Fp2", "F3", "F4", "C3", "C4", "P3", "P4",
    "O1", "O2", "F7", "F8", "T3", "T4", "T5", "T6",
    "Fz", "Cz", "Pz",
]
ALL_CHANNELS = STANDARD_EEG_CHANNELS + ["ECG"]
DEFAULT_TOPOLOGY = {
    "mode": "topk",
    "k": 5,
    "threshold": 0.0,
    "directed": True,
    "weighted": True,
}
TE_PARAMS = {"q": 3, "stride": 4}

_REPO_ROOT = Path(__file__).resolve().parents[1]
_TE_ALGO_VERSION = "masked-segments-multiwindow-v3-skip-degenerate"
_DEFAULT_TE_PARAMS = {"q": 3, "stride": 4}


def _pids_tag(patient_ids) -> str:
    return hashlib.md5(",".join(sorted(patient_ids)).encode()).hexdigest()[:8]


def _params_tag(params, source_salt="") -> str:
    cfg = json.dumps(params, sort_keys=True)
    return hashlib.md5(
        (cfg + "|" + _TE_ALGO_VERSION + source_salt).encode()
    ).hexdigest()[:8]


def _safe_relative_upload_path(upload_name: str) -> Path:
    from pathlib import PurePosixPath, PureWindowsPath

    normalized = str(upload_name).replace("\\", "/")
    posix_path = PurePosixPath(normalized)
    windows_path = PureWindowsPath(normalized)
    if (
        not normalized
        or posix_path.is_absolute()
        or windows_path.is_absolute()
        or windows_path.drive
        or any(part in ("..", "") for part in posix_path.parts)
    ):
        raise ValueError(f"Unsafe or invalid uploaded relative path: {upload_name!r}")

    parts = [part for part in posix_path.parts if part not in (".", "")]
    if not parts:
        raise ValueError(f"Invalid uploaded file path: {upload_name!r}")
    return Path(*parts)


def stage_uploaded_wfdb_folder(uploaded_files, destination: str | Path):
    destination = Path(destination).resolve()
    destination.mkdir(parents=True, exist_ok=True)

    saved = []
    seen = set()
    for uploaded in uploaded_files:
        relative_path = _safe_relative_upload_path(uploaded.name)
        if relative_path.suffix.lower() not in {".hea", ".mat"}:
            continue

        relative_key = relative_path.as_posix().casefold()
        if relative_key in seen:
            raise ValueError(
                f"The uploaded folder contains a duplicate relative filename: {relative_path}"
            )
        seen.add(relative_key)

        target = (destination / relative_path).resolve()
        if destination not in target.parents:
            raise ValueError(f"Uploaded path escapes the staging folder: {relative_path}")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(uploaded.getvalue())
        saved.append(relative_path)

    hea_count = sum(path.suffix.lower() == ".hea" for path in saved)
    mat_count = sum(path.suffix.lower() == ".mat" for path in saved)
    if hea_count == 0 or mat_count == 0:
        raise ValueError(
            "The selected folder must contain both WFDB .hea headers and their .mat signal files. "
            f"Found {hea_count} .hea and {mat_count} .mat files."
        )

    return {
        "files_saved": len(saved),
        "hea_count": hea_count,
        "mat_count": mat_count,
        "relative_paths": [path.as_posix() for path in saved],
    }


def discover_wfdb_pairs(folder: str | Path):
    from pathlib import PurePosixPath

    folder = Path(folder).resolve()
    eeg_headers = sorted(
        folder.rglob("*EEG.hea"),
        key=lambda path: path.relative_to(folder).as_posix(),
    )
    pairs = []
    unmatched = []

    for eeg_header in eeg_headers:
        relative_eeg = PurePosixPath(eeg_header.relative_to(folder).as_posix())
        ecg_name = relative_eeg.name.replace("EEG", "ECG")
        relative_ecg = relative_eeg.with_name(ecg_name)
        ecg_header = folder.joinpath(*relative_ecg.parts)
        if not ecg_header.is_file():
            unmatched.append(relative_eeg.as_posix())
            continue
        pairs.append(
            {
                "eeg_header_path": eeg_header,
                "ecg_header_path": ecg_header,
                "eeg_relative_path": relative_eeg.as_posix(),
                "ecg_relative_path": relative_ecg.as_posix(),
            }
        )

    if not pairs:
        details = (
            " Unmatched EEG headers: " + ", ".join(unmatched[:10])
            if unmatched else ""
        )
        raise ValueError(
            "No matching WFDB EEG/ECG header pairs were found. Expected files named "
            "*EEG.hea and *ECG.hea in the same folder, with matching names apart "
            "from EEG/ECG." + details
        )

    pair_folders = sorted({Path(item["eeg_relative_path"]).parent.as_posix() for item in pairs})
    if len(pair_folders) > 1:
        raise ValueError(
            "The selected folder contains EEG/ECG pairs in multiple subfolders: "
            + ", ".join(pair_folders[:10])
            + ". Upload one patient's raw recording folder only, not a parent folder "
            "containing several patients."
        )

    return pairs, unmatched


def read_wfdb_pair_paths(pair: dict):
    eeg_header = Path(pair["eeg_header_path"])
    ecg_header = Path(pair["ecg_header_path"])

    eeg_record = wfdb.rdrecord(str(eeg_header.with_suffix("")), physical=True)
    ecg_record = wfdb.rdrecord(str(ecg_header.with_suffix("")), physical=True)

    eeg_indices = qc.validate_pair(eeg_record, ecg_record, STANDARD_EEG_CHANNELS)
    source_fs = float(eeg_record.fs)
    rounded_fs = int(round(source_fs))
    if abs(source_fs - rounded_fs) > 1e-6:
        raise ValueError(
            f"Non-integer source sampling rate ({source_fs} Hz) is not supported "
            "by the uploaded resampling function."
        )

    eeg_signal = np.asarray(eeg_record.p_signal, dtype=float).copy()
    ecg_signal = np.asarray(ecg_record.p_signal, dtype=float).copy()
    return {
        "eeg_record": eeg_signal,
        "ecg_record": ecg_signal,
        "eeg_channel_names": list(eeg_record.sig_name),
        "ecg_channel_names": list(ecg_record.sig_name),
        "eeg_indices": list(eeg_indices),
        "source_fs": rounded_fs,
        "source_samples": int(eeg_record.sig_len),
        "source_duration_seconds": int(eeg_record.sig_len) / source_fs,
        "base_time": str(getattr(eeg_record, "base_time", None) or "") or None,
        "base_date": str(getattr(eeg_record, "base_date", None) or "") or None,
        "segment_relative_path": pair["eeg_relative_path"],
        "ecg_header_relative_path": pair["ecg_relative_path"],
    }


def _extract_raw_window(raw_pair: dict, start: int, end: int):
    fs = int(raw_pair["source_fs"])
    eeg_record = raw_pair["eeg_record"]
    ecg_record = raw_pair["ecg_record"]
    if start < 0 or end > eeg_record.shape[0] or end - start < REQUIRED_SECONDS * fs:
        raise ValueError(
            f"Window {start}:{end} is outside the {eeg_record.shape[0]}-sample "
            f"recording {raw_pair['segment_relative_path']}."
        )

    raw_eeg = eeg_record[start:end, raw_pair["eeg_indices"]].T
    raw_ecg = ecg_record[start:end, 0:1].T
    _, eeg_mask = pp.handle_missing_data_and_mask(raw_eeg, fs=fs, max_gap_ms=19.5)
    _, ecg_mask = pp.handle_missing_data_and_mask(raw_ecg, fs=fs, max_gap_ms=19.5)
    return {
        "raw_eeg": raw_eeg,
        "raw_ecg": raw_ecg,
        "eeg_mask_native": eeg_mask,
        "ecg_mask_native": ecg_mask,
        "offset_samples": int(start),
        "end_samples": int(end),
        "offset_minutes": int(start) / (fs * 60.0),
        "source_fs": fs,
        "source_samples": int(raw_pair["source_samples"]),
        "source_duration_seconds": raw_pair["source_duration_seconds"],
        "segment_relative_path": raw_pair["segment_relative_path"],
        "ecg_header_relative_path": raw_pair["ecg_header_relative_path"],
    }


RECORDING_NAME_RE = re.compile(r"^(?P<pid>\d+)_(?P<start>\d+)_(?P<end>\d+)$")


class RecordingSelectionError(ValueError):
    pass


def derive_patient_id(raw_pairs: list[dict], entered_id: str = "") -> str:
    for pair in raw_pairs:
        match = re.match(r"(\d{3,5})_", Path(pair["segment_relative_path"]).name)
        if match:
            return match.group(1)
    return str(entered_id).strip() or "recording"


def _recording_time_range(pair: dict):
    stem = re.sub(
        r"[_-](EEG|ECG)$",
        "",
        Path(pair["segment_relative_path"]).stem,
        flags=re.IGNORECASE,
    )
    match = RECORDING_NAME_RE.match(stem)
    if match is None:
        return None
    return match.group("pid"), int(match.group("start")), int(match.group("end"))


def parse_recordings(raw_pairs: list[dict]) -> list[dict]:
    recordings = []
    seen = set()
    for pair in raw_pairs:
        parsed = _recording_time_range(pair)
        if parsed is None or parsed in seen:
            continue
        seen.add(parsed)
        recordings.append(
            {
                "pair": pair,
                "patient_id": parsed[0],
                "start_hour": parsed[1],
                "end_hour": parsed[2],
            }
        )
    return sorted(recordings, key=lambda item: (item["start_hour"], item["end_hour"]))


def split_recording_clusters(recordings: list[dict]) -> list[list[dict]]:
    if len(recordings) < 2:
        return [recordings] if recordings else []
    starts = [item["start_hour"] for item in recordings]
    gaps = sorted(
        (later - earlier for earlier, later in zip(starts, starts[1:])),
        reverse=True,
    )
    largest = gaps[0]
    next_largest = gaps[1] if len(gaps) > 1 else 0
    if largest <= 0 or largest < max(2, 2 * next_largest):
        return [recordings]
    split_at = next(
        index + 1
        for index, (earlier, later) in enumerate(zip(starts, starts[1:]))
        if later - earlier == largest
    )
    return [recordings[:split_at], recordings[split_at:]]


def _legacy_mask_from_arrays(raw_eeg, raw_ecg, source_fs):
    combined = np.vstack((raw_eeg, raw_ecg))
    missing = (
        np.isnan(combined)
        | np.isinf(combined)
        | (np.abs(combined) < 1e-6)
    )
    native_mask = (~missing).astype(np.int8)
    num_samples = int(round(combined.shape[1] * TARGET_FS / int(source_fs)))
    mask_indices = np.linspace(0, native_mask.shape[1] - 1, num_samples).astype(int)
    return native_mask, native_mask[:, mask_indices]


def _legacy_observability_mask(cluster: list[dict], fallback_pair: dict, start: int, end: int):
    for recording in cluster:
        pair = recording["pair"]
        fs = int(pair["source_fs"])
        step = REQUIRED_SECONDS * fs
        total = int(pair["source_samples"])
        for offset in range(0, total - step + 1, step):
            raw_eeg = pair["eeg_record"][offset:offset + step, pair["eeg_indices"]].T
            raw_ecg = pair["ecg_record"][offset:offset + step, 0:1].T
            native_mask, resampled_mask = _legacy_mask_from_arrays(raw_eeg, raw_ecg, fs)
            if qc.eligible(native_mask[:19], raw_eeg.shape):
                return resampled_mask
    raw_eeg = fallback_pair["eeg_record"][start:end, fallback_pair["eeg_indices"]].T
    raw_ecg = fallback_pair["ecg_record"][start:end, 0:1].T
    _, resampled_mask = _legacy_mask_from_arrays(
        raw_eeg, raw_ecg, int(fallback_pair["source_fs"])
    )
    return resampled_mask


def _first_eligible_window(pair: dict):
    fs = int(pair["source_fs"])
    step = REQUIRED_SECONDS * fs
    total = int(pair["source_samples"])
    for start in range(0, total - step + 1, step):
        window = _extract_raw_window(pair, start, start + step)
        if qc.eligible(window["eeg_mask_native"], window["raw_eeg"].shape):
            return window
    return None


def select_inference_windows(raw_pairs: list[dict], patient_id: str = "") -> list[dict]:
    recordings = parse_recordings(raw_pairs)
    if not recordings:
        raise RecordingSelectionError(
            "No uploaded recording filename matches the expected "
            "<patient_id>_<start>_<end>EEG.hea acquisition-time pattern (for "
            "example 0354_001_005_EEG.hea). Upload one patient's raw WFDB "
            "segment folder."
        )

    clusters = split_recording_clusters(recordings)
    labels = ("early", "late") if len(clusters) == 2 else ("single time range",)
    selected = []
    for label, cluster in zip(labels, clusters):
        for recording in cluster:
            window = _first_eligible_window(recording["pair"])
            if window is None:
                continue
            window.update(
                label=label,
                selection_source="acquisition_time_cluster",
                recording_start_hour=recording["start_hour"],
                recording_end_hour=recording["end_hour"],
                observability_mask=_legacy_observability_mask(
                    cluster,
                    recording["pair"],
                    window["offset_samples"],
                    window["end_samples"],
                ),
            )
            selected.append(window)
            break
        else:
            raise RecordingSelectionError(
                f"Every recording in the {label} time range is shorter than the "
                f"{REQUIRED_SECONDS} s window or has no eligible 5-minute window "
                f"(<=30% EEG missing) in "
                f"({', '.join(item['pair']['segment_relative_path'] for item in cluster)})."
            )
    return selected


def preprocess_selected_windows(windows: list[dict]):
    processed_windows = []
    native_eeg_masks = []
    native_ecg_masks = []
    for window in windows:
        source_fs = int(window["source_fs"])
        raw_eeg = np.asarray(window["raw_eeg"], dtype=float)
        raw_ecg = np.asarray(window["raw_ecg"], dtype=float)

        masked_raw_eeg, _ = pp.handle_missing_data_and_mask(
            raw_eeg, fs=source_fs, max_gap_ms=19.5
        )
        masked_raw_ecg, _ = pp.handle_missing_data_and_mask(
            raw_ecg, fs=source_fs, max_gap_ms=19.5
        )
        combined_mask = np.vstack(
            (window["eeg_mask_native"], window["ecg_mask_native"])
        )

        resampled_eeg = pp.standardize_sampling_rate(
            masked_raw_eeg, source_fs, TARGET_FS
        )
        resampled_ecg = pp.standardize_sampling_rate(
            masked_raw_ecg, source_fs, TARGET_FS
        )
        num_samples = resampled_eeg.shape[1]
        mask_indices = np.linspace(
            0, combined_mask.shape[1] - 1, num_samples
        ).astype(int)
        resampled_mask = combined_mask[:, mask_indices]

        filtered_eeg = pp.apply_butterworth_filter(
            resampled_eeg, fs=TARGET_FS, modality="EEG"
        )
        filtered_ecg = pp.apply_butterworth_filter(
            resampled_ecg, fs=TARGET_FS, modality="ECG"
        )

        filtered_eeg = pp.normalize_eeg_amplitude(filtered_eeg)

        expected_samples = REQUIRED_SECONDS * TARGET_FS
        if filtered_eeg.shape != (19, expected_samples):
            raise ValueError(
                "Preprocessing produced an unexpected EEG shape: "
                f"{filtered_eeg.shape}; expected (19, {expected_samples})."
            )
        if filtered_ecg.shape != (1, expected_samples):
            raise ValueError(
                "Preprocessing produced an unexpected ECG shape: "
                f"{filtered_ecg.shape}; expected (1, {expected_samples})."
            )
        if resampled_mask.shape != (20, expected_samples):
            raise ValueError(
                "Preprocessing produced an unexpected missing-mask shape: "
                f"{resampled_mask.shape}; expected (20, {expected_samples})."
            )
        if not (
            np.isfinite(filtered_eeg).all()
            and np.isfinite(filtered_ecg).all()
        ):
            raise ValueError("Preprocessed signals still contain NaN or infinite samples.")

        observability_mask = window.get("observability_mask")
        if observability_mask is None:
            _, observability_mask = _legacy_mask_from_arrays(raw_eeg, raw_ecg, source_fs)
        processed = {
            "eeg_clean": filtered_eeg,
            "ecg_clean": filtered_ecg,
            "channel_names": np.asarray(ALL_CHANNELS),
            "sampling_rate": TARGET_FS,
            "missing_mask": resampled_mask.astype(np.int8),
            "observability_mask": np.asarray(observability_mask, dtype=np.int8),
        }
        processed_windows.append(processed)
        native_eeg_masks.append(window["eeg_mask_native"])
        native_ecg_masks.append(window["ecg_mask_native"])

    qc_eeg = np.concatenate([item["eeg_clean"] for item in processed_windows], axis=1)
    qc_mask = np.concatenate([item["missing_mask"] for item in processed_windows], axis=1)
    if qc_eeg.shape[1] != qc.EXPECTED_SAMPLES:
        repeats = -(-qc.EXPECTED_SAMPLES // qc_eeg.shape[1])
        qc_eeg = np.tile(qc_eeg, (1, repeats))[:, : qc.EXPECTED_SAMPLES]
        qc_mask = np.tile(qc_mask, (1, repeats))[:, : qc.EXPECTED_SAMPLES]
    quality = qc.signal_quality(qc_eeg, qc_mask)
    qc.validate_quality(quality)
    quality["native_EEG_counts"] = qc.mask_counts(np.concatenate(native_eeg_masks, axis=1))
    quality["native_ECG_counts"] = qc.mask_counts(np.concatenate(native_ecg_masks, axis=1))
    return processed_windows, quality


def _eeg_observability_bits(missing_mask, n_clips: int) -> np.ndarray:
    mask = np.asarray(missing_mask)
    if mask.ndim != 2 or mask.shape[0] != 20:
        raise ValueError(f"missing_mask must be (20, T); got {mask.shape}.")
    samples_per_segment = TARGET_FS * 10
    n_segments = mask.shape[1] // samples_per_segment
    if n_segments < n_clips:
        raise ValueError(
            f"missing_mask covers {n_segments} full 10-second segments but "
            f"the feature table has {n_clips} clips."
        )
    observed = mask[:, : n_segments * samples_per_segment].reshape(
        20, n_segments, samples_per_segment
    ).mean(axis=2)
    return (observed[:19, :n_clips].T >= OBS_THRESHOLD).astype(np.float64)


def build_model_node_features(feature_df: pd.DataFrame, missing_mask=None):
    eeg_columns = [
        f"{channel}_{band}"
        for channel in STANDARD_EEG_CHANNELS
        for band in ("Delta", "Theta", "Alpha", "Beta")
    ]
    missing_eeg = [col for col in eeg_columns if col not in feature_df.columns]
    missing_hrv = [col for col in HRV_COLUMNS if col not in feature_df.columns]
    if missing_eeg or missing_hrv:
        raise ValueError(
            f"Feature table is missing expected columns. EEG={missing_eeg}; HRV={missing_hrv}"
        )

    n_clips = len(feature_df)
    if n_clips == 0:
        raise ValueError("The feature extraction stage returned no epochs.")

    eeg_absolute = feature_df[eeg_columns].to_numpy(dtype=np.float64).reshape(
        n_clips, 19, 4
    )
    if not np.isfinite(eeg_absolute).all():
        raise ValueError(
            "One or more EEG band-power values are non-finite. "
            "Check the selected raw segment and EEG signal quality."
        )

    band_totals = eeg_absolute.sum(axis=2, keepdims=True)
    eeg_relative = np.divide(
        eeg_absolute,
        band_totals,
        out=np.zeros_like(eeg_absolute, dtype=np.float64),
        where=(band_totals != 0),
    )

    hrv_raw = feature_df[HRV_COLUMNS].to_numpy(dtype=np.float64)
    hrv_validity = np.isfinite(hrv_raw).astype(np.float64)
    hrv_filled = hrv_raw.copy()
    no_patient_median = []
    reference_medians = None
    for feature_idx, feature_name in enumerate(HRV_COLUMNS):
        valid_values = hrv_raw[np.isfinite(hrv_raw[:, feature_idx]), feature_idx]
        if valid_values.size:
            median_value = float(np.median(valid_values))
        else:
            if reference_medians is None:
                payload = json.loads(HRV_MEDIANS_PATH.read_text())
                reference_medians = payload["medians"]
            median_value = float(reference_medians[feature_name])
            no_patient_median.append(feature_name)
        bad = ~np.isfinite(hrv_filled[:, feature_idx])
        hrv_filled[bad, feature_idx] = median_value

    if np.any(hrv_filled < 0):
        raise ValueError(
            "A calculated HRV feature is negative; log1p input must be non-negative."
        )
    hrv_log = np.log1p(hrv_filled)[:, None, :]

    x_values = np.concatenate([eeg_relative, hrv_log], axis=1)

    mask_values = np.ones((n_clips, 20, 4), dtype=np.float64)
    mask_values[:, 19:20, :] = hrv_validity[:, None, :]
    if missing_mask is None:
        logger.warning(
            "no mask supplied; EEG observability bits fall back to 1.0 and "
            "inference no longer matches training"
        )
    else:
        mask_values[:, :19, :] = _eeg_observability_bits(
            missing_mask, n_clips
        )[:, :, None]

    model_x = np.concatenate([x_values, mask_values], axis=2)
    if model_x.shape != (n_clips, 20, 8):
        raise RuntimeError(f"Unexpected GAT input shape: {model_x.shape}")
    if not np.isfinite(model_x).all():
        raise ValueError("The assembled GAT node-feature matrix contains non-finite values.")

    return model_x, {
        "hrv_missing_counts": {
            name: int((hrv_validity[:, i] == 0).sum())
            for i, name in enumerate(HRV_COLUMNS)
        },
        "hrv_entirely_unobserved": no_patient_median,
    }


def te_xy(x, y, q=3, eps=1e-12):
    x = np.asarray(x, dtype=np.float64).ravel()
    y = np.asarray(y, dtype=np.float64).ravel()
    n = len(x)
    if len(y) != n or n < 16:
        return 0.0

    x_past = x[:-1]
    y_past = y[:-1]
    y_future = y[1:]

    def _bin(values):
        edges = np.percentile(values, np.linspace(0, 100, q + 1))
        edges[0] -= 1.0
        edges[-1] += 1.0
        return np.clip(np.digitize(values, edges) - 1, 0, q - 1)

    dx = _bin(x_past)
    dy = _bin(y_past)
    dy_future = _bin(y_future)
    p, _ = np.histogramdd((dy_future, dy, dx), bins=q)
    p = p / p.sum()

    p_yf_yp = p.sum(axis=2)
    p_yp = p_yf_yp.sum(axis=0, keepdims=True)
    h_cond_y = -np.sum(
        p_yf_yp * np.log2(p_yf_yp / (p_yp + eps) + eps)
    )
    p_yp_xp = p.sum(axis=0, keepdims=True)
    h_cond_both = -np.sum(
        p * np.log2(p / (p_yp_xp + eps) + eps)
    )
    return float(max(h_cond_y - h_cond_both, 0.0))


def te_pair_masked(x, y, mask, q=3, min_run=16):
    x = np.asarray(x, dtype=np.float64).ravel()
    y = np.asarray(y, dtype=np.float64).ravel()
    mask = np.asarray(mask, dtype=bool).ravel()
    if mask.shape != x.shape or len(x) != len(y):
        raise ValueError("x, y and mask must share the same one-dimensional length")
    if not mask.any():
        return 0.0

    transitions = np.flatnonzero(
        np.diff(np.concatenate(([False], mask, [False])))
    )
    total = 0.0
    total_weight = 0
    for start, end in zip(transitions[0::2], transitions[1::2]):
        run_len = end - start
        if run_len < min_run:
            continue
        total += run_len * te_xy(x[start:end], y[start:end], q=q)
        total_weight += run_len
    return float(total / total_weight) if total_weight else 0.0


def compute_recording_te_matrix(processed: dict, progress: Callable | None = None):
    signals = np.concatenate(
        [processed["eeg_clean"], processed["ecg_clean"]], axis=0
    ).astype(np.float64)
    masks = np.asarray(processed["missing_mask"], dtype=bool)
    if signals.shape[0] != 20 or masks.shape != signals.shape:
        raise ValueError(
            f"TE expects 20 signals and a matching mask; got {signals.shape} and {masks.shape}."
        )

    stride = int(TE_PARAMS["stride"])
    sub = signals[:, ::stride]
    sub_mask = masks[:, ::stride]
    te_matrix = np.zeros((20, 20), dtype=np.float32)

    for source in range(20):
        for target in range(20):
            if source == target:
                continue
            te_matrix[source, target] = te_pair_masked(
                sub[source],
                sub[target],
                sub_mask[source] & sub_mask[target],
                q=int(TE_PARAMS["q"]),
            )
        if progress is not None:
            progress(source + 1, 20)

    return te_matrix


TE_NPZ_KEYS = ("te", "te_mean", "holdout_te", "arr_0")


def _validated_te_matrix(matrix) -> np.ndarray:
    matrix = np.asarray(matrix, dtype=np.float32)
    if matrix.shape != (20, 20):
        raise ValueError(f"Expected a 20x20 TE matrix, received {matrix.shape}.")
    if not np.isfinite(matrix).all() or np.any(matrix < 0):
        raise ValueError("The TE matrix must contain finite, non-negative values.")
    return matrix


def _npz_te_matrix(archive) -> np.ndarray:
    key = next((k for k in TE_NPZ_KEYS if k in archive.files), None)
    if key is None:
        raise ValueError(
            "The .npz file must contain an array named 'te' or 'te_mean'."
        )
    return _validated_te_matrix(archive[key])


def load_te_matrix_upload(uploaded_file) -> np.ndarray:
    if uploaded_file is None:
        raise ValueError("No TE matrix file was supplied.")
    payload = BytesIO(uploaded_file.getvalue())
    suffix = Path(uploaded_file.name).suffix.lower()
    if suffix == ".npy":
        matrix = _validated_te_matrix(np.load(payload, allow_pickle=False))
    elif suffix == ".npz":
        with np.load(payload, allow_pickle=False) as archive:
            matrix = _npz_te_matrix(archive)
    else:
        raise ValueError("The optional TE graph file must be .npy or .npz.")
    return matrix


def load_cohort_te_matrix():
    connectivity_dir = _REPO_ROOT / "results" / "connectivity"
    spec_path = connectivity_dir / "cohort_te.json"
    if not spec_path.exists():
        raise FileNotFoundError(
            f"Cohort TE descriptor not found: {spec_path}. Restore "
            "results/connectivity/ from the release (cohort_te.json plus the "
            "te_agg_holdout_* cache) so the graph can be located."
        )
    spec = json.loads(spec_path.read_text())
    expected_params_tag = _params_tag(
        spec.get("te_params", _DEFAULT_TE_PARAMS), spec.get("source_salt", "")
    )
    if spec.get("params_tag") != expected_params_tag:
        raise RuntimeError(
            "cohort_te.json params_tag %r no longer matches the TE estimator in "
            "this build (%r); rebuild cohort_te.json and the TE cache."
            % (spec.get("params_tag"), expected_params_tag)
        )
    cache_path = connectivity_dir / spec["cache_file"]
    if not cache_path.exists():
        raise FileNotFoundError(
            f"Cohort TE cache missing: {cache_path}. Restore "
            "results/connectivity/ from the release, or rerun "
            "src/graph/fold_graphs.py to regenerate the CV-pool mean TE matrix."
        )
    with np.load(cache_path, allow_pickle=False) as archive:
        matrix = _npz_te_matrix(archive)
    return matrix, cache_path


def build_graph(te_matrix: np.ndarray):
    edge_index, edge_weight = build_adjacency(
        te_matrix,
        n_nodes=20,
        mode=DEFAULT_TOPOLOGY["mode"],
        k=DEFAULT_TOPOLOGY["k"],
        threshold=DEFAULT_TOPOLOGY["threshold"],
        directed=DEFAULT_TOPOLOGY["directed"],
        weighted=DEFAULT_TOPOLOGY["weighted"],
    )
    peak = float(edge_weight.max()) if edge_weight.size else 0.0
    if peak > 0:
        edge_weight = (edge_weight / peak).astype(np.float32)
    return edge_index, edge_weight


def infer_gat_architecture(state_dict: dict) -> dict:
    if not isinstance(state_dict, dict):
        raise TypeError("The checkpoint must contain a model state_dict.")

    conv_indices = sorted(
        int(key.split(".")[1])
        for key in state_dict
        if key.startswith("convs.") and key.endswith(".lin_l.weight")
    )
    if not conv_indices or conv_indices != list(range(len(conv_indices))):
        raise ValueError(
            "Could not identify a consecutive GAT layer sequence in the checkpoint."
        )

    first_att = state_dict.get("convs.0.att")
    first_linear = state_dict.get("convs.0.lin_l.weight")
    if first_att is None or first_linear is None:
        raise ValueError(
            "Checkpoint is missing convs.0.att or convs.0.lin_l.weight; "
            "cannot infer the GAT architecture."
        )
    if first_att.ndim != 3 or first_att.shape[0] != 1:
        raise ValueError(
            f"Unexpected first-layer attention shape: {tuple(first_att.shape)}."
        )
    if first_linear.ndim != 2:
        raise ValueError(
            f"Unexpected first-layer linear shape: {tuple(first_linear.shape)}."
        )

    n_heads = int(first_att.shape[1])
    hidden = int(first_att.shape[2])
    in_channels = int(first_linear.shape[1])
    expected_first_output = n_heads * hidden
    if int(first_linear.shape[0]) != expected_first_output:
        raise ValueError(
            "Checkpoint tensor dimensions are inconsistent: first layer has "
            f"{first_linear.shape[0]} output rows, but heads × hidden is "
            f"{n_heads} × {hidden} = {expected_first_output}."
        )

    for layer_index in conv_indices:
        att = state_dict.get(f"convs.{layer_index}.att")
        if att is None or tuple(att.shape) != (1, n_heads, hidden):
            got = None if att is None else tuple(att.shape)
            raise ValueError(
                f"GAT layer {layer_index} attention shape {got} does not match "
                f"the inferred architecture (1, {n_heads}, {hidden})."
            )

    edge_feature = any(
        key.startswith("convs.") and ".lin_edge." in key
        for key in state_dict
    )
    mil_weight = state_dict.get("mil.w.weight")
    mil_heads = int(mil_weight.shape[0]) if mil_weight is not None else 0

    return {
        "in_channels": in_channels,
        "hidden": hidden,
        "n_layers": len(conv_indices),
        "n_heads": n_heads,
        "dropout": 0.0,
        "weighted": True,
        "edge_feature": edge_feature,
        "mil_heads": mil_heads,
    }


def load_gat_model(checkpoint_path: str | Path, device: str = "cpu"):
    checkpoint_path = Path(checkpoint_path)
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"GAT checkpoint not found: {checkpoint_path}")

    state_dict = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True,
    )
    model_config = infer_gat_architecture(state_dict)
    if model_config["in_channels"] != 8:
        raise ValueError(
            "The bundled checkpoint expects "
            f"{model_config['in_channels']} input features per node, but this "
            "Streamlit pipeline constructs 8. Checkpoint and feature pipeline "
            "are not compatible."
        )

    model = GATv2Model(**model_config).to(device)
    model.load_state_dict(state_dict, strict=True)
    model.eval()
    return model


def run_gat_inference(
    model,
    node_features: np.ndarray,
    edge_index: np.ndarray,
    edge_weight: np.ndarray,
    device: str = "cpu",
):
    node_features = np.asarray(node_features, dtype=np.float32)
    edge_index = np.asarray(edge_index, dtype=np.int64)
    edge_weight = np.asarray(edge_weight, dtype=np.float32)

    if node_features.ndim != 3 or node_features.shape[1:] != (20, 8):
        raise ValueError(
            f"Expected node features (n_clips, 20, 8), got {node_features.shape}."
        )
    if edge_index.ndim != 2 or edge_index.shape[0] != 2:
        raise ValueError(f"Expected edge_index shape (2, E), got {edge_index.shape}.")
    if edge_weight.shape != (edge_index.shape[1],):
        raise ValueError("edge_weight length must equal the number of graph edges.")

    edge_index_t = torch.as_tensor(edge_index, dtype=torch.long, device=device)
    edge_weight_t = torch.as_tensor(edge_weight, dtype=torch.float32, device=device)
    clip_probs = []
    attention_sum = np.zeros((20, 20), dtype=np.float64)
    attention_count = np.zeros((20, 20), dtype=np.float64)

    model.eval()
    with torch.inference_mode():
        for clip_x in node_features:
            x_t = torch.as_tensor(clip_x, dtype=torch.float32, device=device)
            probability, attention = model(
                x_t,
                edge_index_t,
                edge_weight_t,
                return_attention=True,
            )
            clip_probs.append(float(probability.reshape(-1)[0].cpu().item()))

            if attention is not None:
                attention_edges, alpha = attention
                alpha_values = alpha.detach().mean(dim=1).cpu().numpy()
                edge_pairs = attention_edges.detach().cpu().numpy()
                for e, score in enumerate(alpha_values):
                    source = int(edge_pairs[0, e])
                    target = int(edge_pairs[1, e])
                    attention_sum[source, target] += float(score)
                    attention_count[source, target] += 1.0

    clip_probs = np.asarray(clip_probs, dtype=np.float64)
    patient_probability = float(np.mean(clip_probs))
    attention_mean = np.divide(
        attention_sum,
        attention_count,
        out=np.zeros_like(attention_sum),
        where=attention_count > 0,
    ).astype(np.float32)

    predicted_class = int(patient_probability >= 0.5)
    prediction_text = (
        "Poor outcome (CPC 3–5)" if predicted_class == 1
        else "Good outcome (CPC 1–2)"
    )
    return {
        "clip_probabilities": clip_probs,
        "patient_probability": patient_probability,
        "predicted_class": predicted_class,
        "prediction_text": prediction_text,
        "mean_attention": attention_mean,
    }
