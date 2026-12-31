import numpy as np
from scipy.signal import butter, filtfilt, resample_poly


def standardize_sampling_rate(signal, orig_fs, target_fs=256):
    if orig_fs == target_fs:
        return signal
    return resample_poly(signal, up=target_fs, down=orig_fs, axis=1)


def apply_butterworth_filter(signal, fs=256, modality='EEG', order=4):
    nyq = 0.5 * fs
    low = 0.5 / nyq
    highcut = 40.0 if modality == 'EEG' else 100.0
    high = highcut / nyq

    b, a = butter(order, [low, high], btype='band')
    signal = np.nan_to_num(signal, nan=0.0, posinf=0.0, neginf=0.0)
    return filtfilt(b, a, signal, axis=1)


def normalize_eeg_amplitude(eeg_signal):
    normalized = eeg_signal.copy()
    for ch in range(eeg_signal.shape[0]):
        channel = eeg_signal[ch, :]
        median = np.median(channel)
        iqr = np.percentile(channel, 75) - np.percentile(channel, 25)
        if iqr > 1e-10:
            normalized[ch, :] = (channel - median) / iqr
    return normalized



def handle_missing_data_and_mask(signal, fs=256, max_gap_ms=19.5):
    FLATLINE_WINDOW = int(0.5 * fs)
    FLATLINE_STD    = 1e-4

    channels, timesteps = signal.shape
    max_gap_samples = int((max_gap_ms / 1000.0) * fs)

    mask = np.ones((channels, timesteps), dtype=np.int8)
    processed_signal = signal.copy()

    for ch in range(channels):
        channel_data = processed_signal[ch, :]

        is_missing = (
            np.isnan(channel_data)
            | np.isinf(channel_data)
            | (np.abs(channel_data) < 1e-6)
        )

        if FLATLINE_WINDOW < timesteps:
            from numpy.lib.stride_tricks import sliding_window_view
            windows = sliding_window_view(channel_data, FLATLINE_WINDOW)
            win_std = np.std(windows, axis=1)
            flat_starts = np.where(win_std < FLATLINE_STD)[0]
            for s in flat_starts:
                is_missing[s:s + FLATLINE_WINDOW] = True

        missing_indices = np.where(is_missing)[0]

        if len(missing_indices) == 0:
            continue

        mask[ch, missing_indices] = 0
        valid_indices = np.where(~is_missing)[0]

        if len(valid_indices) == 0:
            processed_signal[ch, :] = 0.0
            continue

        interpolated_data = np.interp(
            np.arange(timesteps), valid_indices, channel_data[valid_indices]
        )

        padded_missing = np.concatenate(([0], is_missing.view(np.int8), [0]))
        changes = np.diff(padded_missing)
        gap_starts = np.where(changes == 1)[0]
        gap_ends = np.where(changes == -1)[0]

        for start, end in zip(gap_starts, gap_ends):
            if (end - start) > max_gap_samples:
                interpolated_data[start:end] = 0.0

        processed_signal[ch, :] = interpolated_data

    return processed_signal, mask
