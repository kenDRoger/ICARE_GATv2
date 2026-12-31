import numpy as np

from scipy.signal import welch
from scipy.integrate import trapezoid



def get_rr_history(
    rr_intervals,
    rr_end_times,
    epoch_end_time,
    lookback_seconds=120
):

    target_start = (
        epoch_end_time
        - lookback_seconds
    )

    target_end = epoch_end_time


    available = (
        rr_end_times <= target_end
    )

    rr_available = (
        rr_intervals[available]
    )

    times_available = (
        rr_end_times[available]
    )

    if len(rr_available) == 0:

        return (
            np.array([], dtype=float),
            np.array([], dtype=float)
        )


    in_window = (
        times_available >= target_start
    )

    rr_window = (
        rr_available[in_window]
    )

    times_window = (
        times_available[in_window]
    )


    if target_start < 0:

        if len(times_window) > 0:

            first_real_time = (
                times_window[0]
            )

            missing_duration = (
                first_real_time
                - target_start
            )

            if (
                missing_duration > 0
                and len(rr_window) > 0
            ):


                median_rr = float(
                    np.median(
                        rr_window
                    )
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

    rr_window = (
        rr_window[keep]
    )

    times_window = (
        times_window[keep]
    )

    order = np.argsort(
        times_window
    )

    rr_window = (
        rr_window[order]
    )

    times_window = (
        times_window[order]
    )

    return (
        rr_window,
        times_window
    )



def calculate_hrv_from_rr(
    rr_intervals,
    rr_end_times,
    epoch_end_time,
    lookback_seconds=120,
    interpolation_fs=4.0
):

    empty_result = {
        "SDNN": np.nan,
        "RMSSD": np.nan,
        "LF": np.nan,
        "HF": np.nan,
    }


    rr_window, times_window = (
        get_rr_history(
            rr_intervals,
            rr_end_times,
            epoch_end_time,
            lookback_seconds
        )
    )


    if len(rr_window) < 3:
        return empty_result


    rr_ms = (
        rr_window * 1000.0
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


    successive_differences = (
        np.diff(rr_ms)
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
        times_window[-1]
        >
        times_window[0]
    ):


        target_start = (
            epoch_end_time
            - lookback_seconds
        )

        target_end = epoch_end_time

        time_grid = np.arange(
            target_start,
            target_end,
            1.0 / interpolation_fs,
            dtype=float
        )


        if len(time_grid) >= int(
            interpolation_fs * 30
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
                        interpolation_fs
                        *
                        lookback_seconds
                    )
                )

                noverlap = (
                    nperseg // 2
                )

                freqs, psd = welch(
                    rr_interpolated,
                    fs=interpolation_fs,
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


                if np.count_nonzero(
                    lf_mask
                ) >= 2:

                    lf = float(
                        trapezoid(
                            psd[lf_mask],
                            freqs[lf_mask]
                        )
                    )


                if np.count_nonzero(
                    hf_mask
                ) >= 2:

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