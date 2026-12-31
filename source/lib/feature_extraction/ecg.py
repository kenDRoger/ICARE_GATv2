import warnings

import numpy as np
import neurokit2 as nk


MIN_RR_SECONDS = 0.30
MAX_RR_SECONDS = 2.00


def detect_r_peaks(ecg_signal, fs):

    ecg_signal = np.asarray(ecg_signal, dtype=float).squeeze()

    if ecg_signal.ndim != 1:
        raise ValueError(
            f"Expected a one-dimensional ECG signal; "
            f"got shape {ecg_signal.shape}."
        )

    if len(ecg_signal) < max(3, int(fs * 2)):
        raise ValueError(
            "ECG recording is too short for reliable R-peak detection."
        )


    if not np.all(np.isfinite(ecg_signal)):

        finite_mask = np.isfinite(ecg_signal)

        if finite_mask.sum() < max(3, int(fs * 2)):
            raise ValueError(
                "ECG contains too few finite samples."
            )

        sample_indices = np.arange(len(ecg_signal))

        ecg_signal = np.interp(
            sample_indices,
            sample_indices[finite_mask],
            ecg_signal[finite_mask],
        )


    _, peak_info = nk.ecg_peaks(
        ecg_signal,
        sampling_rate=fs,
        method="pantompkins1985",
    )

    peaks = np.asarray(
        peak_info.get("ECG_R_Peaks", []),
        dtype=int
    ).ravel()

    peaks = peaks[
        (peaks >= 0) &
        (peaks < len(ecg_signal))
    ]

    peaks = np.unique(peaks)

    if len(peaks) < 3:

        warnings.warn(
            f"Pan-Tompkins detected only {len(peaks)} R-peaks. "
            "HRV values may be unavailable. "
            "Check ECG scale, polarity, sampling rate, "
            "and signal quality."
        )

    return peaks


def build_rr_series(r_peaks, fs,
                    min_rr_seconds=MIN_RR_SECONDS,
                    max_rr_seconds=MAX_RR_SECONDS):

    r_times = (
        np.asarray(r_peaks, dtype=float)
        / float(fs)
    )

    if len(r_times) < 2:
        return (
            np.array([], dtype=float),
            np.array([], dtype=float)
        )


    rr_all = np.diff(r_times)

    rr_end_times_all = r_times[1:]


    valid = (
        np.isfinite(rr_all)
        &
        (rr_all >= min_rr_seconds)
        &
        (rr_all <= max_rr_seconds)
    )

    rr_intervals = rr_all[valid]

    rr_end_times = rr_end_times_all[valid]

    return rr_intervals, rr_end_times
