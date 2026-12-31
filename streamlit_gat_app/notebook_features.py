import os
import glob
import warnings

import numpy as np
import pandas as pd
import neurokit2 as nk

from scipy.signal import welch
from scipy.integrate import trapezoid













WINDOW_SECONDS = 10







HRV_LOOKBACK_SECONDS = 120


HRV_INTERPOLATION_FS = 4.0






MIN_RR_SECONDS = 0.30
MAX_RR_SECONDS = 2.00






BANDS = {
    "delta": (0.5, 4),
    "theta": (4, 8),
    "alpha": (8, 13),
    "beta": (13, 30),
}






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






def build_rr_series(r_peaks, fs):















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
        (rr_all >= MIN_RR_SECONDS)
        &
        (rr_all <= MAX_RR_SECONDS)
    )

    rr_intervals = rr_all[valid]

    rr_end_times = rr_end_times_all[valid]

    return rr_intervals, rr_end_times






def get_rr_history(
    rr_intervals,
    rr_end_times,
    epoch_end_time
):




























    target_start = (
        epoch_end_time
        - HRV_LOOKBACK_SECONDS
    )

    target_end = epoch_end_time





    available = (
        rr_end_times <= target_end
    )

    rr_available = rr_intervals[available]

    times_available = rr_end_times[available]

    if len(rr_available) == 0:
        return (
            np.array([], dtype=float),
            np.array([], dtype=float)
        )





    in_window = (
        times_available >= target_start
    )

    rr_window = rr_available[in_window]

    times_window = times_available[in_window]








    if target_start < 0:


        if len(times_window) > 0:

            first_real_time = times_window[0]

            missing_duration = (
                first_real_time
                - target_start
            )

            if (
                missing_duration > 0
                and len(rr_window) > 0
            ):





                median_rr = float(
                    np.median(rr_window)
                )

                if (
                    np.isfinite(median_rr)
                    and median_rr > 0
                ):

                    n_pad = int(
                        np.ceil(
                            missing_duration
                            / median_rr
                        )
                    )

                    if n_pad > 0:





                        if len(rr_window) >= 2:

                            reflected_rr = np.pad(
                                rr_window,
                                (n_pad, 0),
                                mode="reflect"
                            )[:n_pad]

                        else:




                            reflected_rr = np.full(
                                n_pad,
                                rr_window[0],
                                dtype=float
                            )





                        reflected_times = (
                            first_real_time
                            -
                            median_rr
                            *
                            np.arange(
                                n_pad,
                                0,
                                -1,
                                dtype=float
                            )
                        )


                        pad_mask = (
                            reflected_times
                            >= target_start
                        )

                        reflected_rr = (
                            reflected_rr[pad_mask]
                        )

                        reflected_times = (
                            reflected_times[pad_mask]
                        )





                        rr_window = np.concatenate(
                            (
                                reflected_rr,
                                rr_window
                            )
                        )

                        times_window = np.concatenate(
                            (
                                reflected_times,
                                times_window
                            )
                        )





    keep = (
        np.isfinite(rr_window)
        &
        np.isfinite(times_window)
        &
        (times_window >= target_start)
        &
        (times_window <= target_end)
    )

    rr_window = rr_window[keep]

    times_window = times_window[keep]


    order = np.argsort(times_window)

    rr_window = rr_window[order]

    times_window = times_window[order]

    return rr_window, times_window






def calculate_hrv_from_rr(
    rr_intervals,
    rr_end_times,
    epoch_end_time
):











    empty_result = {
        "SDNN": np.nan,
        "RMSSD": np.nan,
        "LF": np.nan,
        "HF": np.nan,
    }





    rr_window, times_window = get_rr_history(
        rr_intervals,
        rr_end_times,
        epoch_end_time
    )





    if len(rr_window) < 3:
        return empty_result


    rr_ms = (
        rr_window
        * 1000.0
    )





    if len(rr_ms) >= 2:

        sdnn = float(
            np.std(
                rr_ms,
                ddof=1
            )
        )

    else:

        sdnn = np.nan





    successive_differences = np.diff(
        rr_ms
    )

    if len(successive_differences) >= 1:

        rmssd = float(
            np.sqrt(
                np.mean(
                    successive_differences ** 2
                )
            )
        )

    else:

        rmssd = np.nan





    lf = np.nan
    hf = np.nan


    if (
        len(rr_window) >= 4
        and
        times_window[-1] > times_window[0]
    ):





        target_start = (
            epoch_end_time
            - HRV_LOOKBACK_SECONDS
        )

        target_end = epoch_end_time

        time_grid = np.arange(
            target_start,
            target_end,
            1.0 / HRV_INTERPOLATION_FS,
            dtype=float
        )





        if len(time_grid) >= int(
            HRV_INTERPOLATION_FS * 30
        ):





            unique_times, unique_indices = (
                np.unique(
                    times_window,
                    return_index=True
                )
            )

            unique_rr_ms = (
                rr_ms[unique_indices]
            )





            if len(unique_times) >= 2:

                rr_interpolated = np.interp(
                    time_grid,
                    unique_times,
                    unique_rr_ms
                )


                rr_interpolated = (
                    rr_interpolated
                    -
                    np.mean(
                        rr_interpolated
                    )
                )

















                nperseg = min(
                    len(rr_interpolated),
                    int(
                        HRV_INTERPOLATION_FS
                        *
                        HRV_LOOKBACK_SECONDS
                    )
                )

                noverlap = (
                    nperseg // 2
                )

                freqs, psd = welch(
                    rr_interpolated,
                    fs=HRV_INTERPOLATION_FS,
                    nperseg=nperseg,
                    noverlap=noverlap,
                    detrend="constant",
                    scaling="density"
                )





                lf_mask = (
                    (freqs >= 0.04)
                    &
                    (freqs < 0.15)
                )





                hf_mask = (
                    (freqs >= 0.15)
                    &
                    (freqs <= 0.40)
                )











                if np.count_nonzero(lf_mask) >= 2:

                    lf = float(
                        trapezoid(
                            psd[lf_mask],
                            freqs[lf_mask]
                        )
                    )

                if np.count_nonzero(hf_mask) >= 2:

                    hf = float(
                        trapezoid(
                            psd[hf_mask],
                            freqs[hf_mask]
                        )
                    )

    return {
        "SDNN": sdnn,
        "RMSSD": rmssd,
        "LF": lf,
        "HF": hf
    }






def extract_notebook_features(eeg, ecg, channel_names, fs, patient_id):









    eeg = np.asarray(eeg, dtype=float)
    ecg = np.asarray(ecg, dtype=float).squeeze()
    channel_names = np.asarray(channel_names).ravel()[:19]

    if eeg.ndim != 2 or eeg.shape[0] != 19:
        raise ValueError(
            f"Expected EEG shape (19, samples), received {eeg.shape}."
        )
    if ecg.ndim != 1:
        raise ValueError(
            f"Expected one-dimensional ECG, received {ecg.shape}."
        )
    if len(channel_names) != 19:
        raise ValueError(
            f"Expected 19 EEG channel names, received {len(channel_names)}."
        )
    if int(fs) != 256:
        raise ValueError(
            f"The uploaded preprocessing pipeline should produce 256 Hz, got {fs} Hz."
        )


    r_peak_error = None
    try:
        r_peaks = detect_r_peaks(ecg, fs)
    except Exception as exc:
        r_peaks = np.array([], dtype=int)
        r_peak_error = f"Pan-Tompkins failed: {type(exc).__name__}: {exc}"

    rr_intervals, rr_end_times = build_rr_series(r_peaks, fs)

    samples_per_window = int(fs * WINDOW_SECONDS)
    num_windows = min(
        eeg.shape[1] // samples_per_window,
        len(ecg) // samples_per_window,
    )
    if num_windows < 1:
        raise ValueError("No complete 10-second EEG/ECG epochs are available.")

    all_rows = []
    for window_idx in range(num_windows):
        start = window_idx * samples_per_window
        end = start + samples_per_window
        epoch_end_time = end / float(fs)
        eeg_window = eeg[:, start:end]

        row = {
            "Patient_ID": str(patient_id),
            "Clip": window_idx + 1,
            "Start_Time": window_idx * WINDOW_SECONDS,
            "End_Time": (window_idx + 1) * WINDOW_SECONDS,
        }


        for channel_idx, channel_name in enumerate(channel_names):
            signal = np.asarray(eeg_window[channel_idx], dtype=float)
            if len(signal) == 0 or not np.all(np.isfinite(signal)):
                for band_name in BANDS:
                    row[f"{channel_name}_{band_name.capitalize()}"] = np.nan
                continue

            nperseg = min(len(signal), int(fs * 4))
            noverlap = min(int(fs * 2), max(0, nperseg - 1))
            freqs, psd = welch(
                signal,
                fs=fs,
                nperseg=nperseg,
                noverlap=noverlap,
                scaling="density",
            )

            for band_name, (low_freq, high_freq) in BANDS.items():
                freq_mask = (freqs >= low_freq) & (freqs < high_freq)
                if np.count_nonzero(freq_mask) >= 2:
                    power = float(trapezoid(psd[freq_mask], freqs[freq_mask]))
                else:
                    power = np.nan
                row[f"{channel_name}_{band_name.capitalize()}"] = power

        hrv = calculate_hrv_from_rr(
            rr_intervals,
            rr_end_times,
            epoch_end_time,
        )
        row["SDNN"] = hrv["SDNN"]
        row["RMSSD"] = hrv["RMSSD"]
        row["LF"] = hrv["LF"]
        row["HF"] = hrv["HF"]
        all_rows.append(row)

    return pd.DataFrame(all_rows), {
        "r_peaks_detected": int(len(r_peaks)),
        "valid_rr_intervals": int(len(rr_intervals)),
        "num_epochs": int(num_windows),
        "r_peak_error": r_peak_error,
    }
