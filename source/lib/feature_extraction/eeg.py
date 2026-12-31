import numpy as np

from scipy.signal import welch
from scipy.integrate import trapezoid



def add_eeg_psd_features(
    row,
    eeg_window,
    channel_names,
    fs,
    bands
):

    for channel_idx, channel_name in enumerate(
        channel_names
    ):


        if (
            channel_idx
            >=
            eeg_window.shape[0]
        ):
            break

        signal = np.asarray(
            eeg_window[channel_idx],
            dtype=float
        )


        if (
            len(signal) == 0
            or
            not np.all(
                np.isfinite(signal)
            )
        ):

            for band_name in bands:

                row[
                    f"{channel_name}_"
                    f"{band_name.capitalize()}"
                ] = np.nan

            continue


        nperseg = min(
            len(signal),
            int(fs * 4)
        )

        noverlap = min(
            int(fs * 2),
            max(
                0,
                nperseg - 1
            )
        )

        freqs, psd = welch(
            signal,
            fs=fs,
            nperseg=nperseg,
            noverlap=noverlap,
            scaling="density"
        )


        for band_name, (
            low_freq,
            high_freq
        ) in bands.items():

            freq_mask = (
                (freqs >= low_freq)
                &
                (freqs < high_freq)
            )

            if np.count_nonzero(
                freq_mask
            ) >= 2:

                power = float(
                    trapezoid(
                        psd[freq_mask],
                        freqs[freq_mask]
                    )
                )

            else:

                power = np.nan

            column_name = (
                f"{channel_name}_"
                f"{band_name.capitalize()}"
            )

            row[column_name] = power

    return row