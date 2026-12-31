import os

import numpy as np
import pandas as pd

from .config import CONFIG

from .data_io import (
    find_npz_files,
    load_patient_npz
)

from .ecg import (
    detect_r_peaks,
    build_rr_series
)

from .eeg import (
    add_eeg_psd_features
)

from .hrv import (
    calculate_hrv_from_rr
)



def process_patient(
    file_path,
    config=CONFIG
):


    patient = load_patient_npz(
        file_path,
        num_eeg_channels=config.num_eeg_channels
    )

    patient_id = patient["patient_id"]
    eeg = patient["eeg"]
    ecg = patient["ecg"]
    channel_names = patient["channel_names"]
    fs = patient["fs"]
    outcome_label = patient["outcome_label"]


    print(
        "Patient ID:",
        patient_id
    )

    print(
        "EEG shape:",
        eeg.shape
    )

    print(
        "ECG shape:",
        ecg.shape
    )

    print(
        "Sampling rate:",
        fs
    )

    print(
        "Outcome:",
        outcome_label
    )


    try:

        r_peaks = detect_r_peaks(
            ecg,
            fs
        )

    except Exception as exc:

        print(
            "ERROR: Pan-Tompkins failed "
            f"for {patient_id}: {exc}"
        )

        r_peaks = np.array(
            [],
            dtype=int
        )


    rr_intervals, rr_end_times = (
        build_rr_series(
            r_peaks,
            fs,
            config.min_rr_seconds,
            config.max_rr_seconds
        )
    )

    print(
        "Pan-Tompkins R-peaks detected:",
        len(r_peaks)
    )

    print(
        "Valid RR intervals:",
        len(rr_intervals)
    )


    samples_per_window = int(
        fs
        *
        config.window_seconds
    )

    num_windows = min(
        eeg.shape[1]
        //
        samples_per_window,

        len(ecg)
        //
        samples_per_window
    )

    print(
        "Number of 10-second clips:",
        num_windows
    )


    patient_rows = []

    for window_idx in range(
        num_windows
    ):


        start = (
            window_idx
            *
            samples_per_window
        )

        end = (
            start
            +
            samples_per_window
        )

        epoch_end_time = (
            end
            /
            float(fs)
        )


        eeg_window = (
            eeg[
                :,
                start:end
            ]
        )


        row = {

            "Patient_ID":
                patient_id,

            "Clip":
                window_idx + 1,

            "Start_Time":
                window_idx
                *
                config.window_seconds,

            "End_Time":
                (
                    window_idx + 1
                )
                *
                config.window_seconds
        }


        add_eeg_psd_features(
            row,
            eeg_window,
            channel_names,
            fs,
            config.bands
        )


        hrv = calculate_hrv_from_rr(
            rr_intervals,
            rr_end_times,
            epoch_end_time,
            config.hrv_lookback_seconds,
            config.hrv_interpolation_fs
        )

        row["SDNN"] = hrv["SDNN"]
        row["RMSSD"] = hrv["RMSSD"]
        row["LF"] = hrv["LF"]
        row["HF"] = hrv["HF"]


        row["Outcome_Label"] = (
            outcome_label
        )


        patient_rows.append(
            row
        )

    return patient_rows



def run_pipeline(
    config=CONFIG
):


    npz_files = find_npz_files(
        config.raw_dir
    )

    print(
        "=" * 70
    )

    print(
        "FILES FOUND"
    )

    print(
        "=" * 70
    )

    print(
        f"Directory: {config.raw_dir}"
    )

    print(
        f"Number of NPZ files: "
        f"{len(npz_files)}"
    )

    for file_path in npz_files:

        print(
            os.path.basename(
                file_path
            )
        )


    all_rows = []

    for file_idx, file_path in enumerate(
        npz_files
    ):

        print(
            "\n"
            +
            "=" * 70
        )

        print(
            f"PROCESSING FILE "
            f"{file_idx + 1}/"
            f"{len(npz_files)}"
        )

        print(
            "=" * 70
        )

        print(
            "File:",
            os.path.basename(
                file_path
            )
        )

        patient_rows = process_patient(
            file_path,
            config
        )

        all_rows.extend(
            patient_rows
        )


    final_df = pd.DataFrame(
        all_rows
    )

    return final_df



def print_diagnostics(
    final_df
):

    print(
        "\n"
        +
        "=" * 70
    )

    print(
        "FINAL DATASET"
    )

    print(
        "=" * 70
    )

    if final_df.empty:

        print(
            "No rows were generated. "
            "Check the data paths and signal lengths."
        )

        return


    print(
        "Number of patients:",
        final_df[
            "Patient_ID"
        ].nunique()
    )

    print(
        "Number of 10-second clips:",
        len(final_df)
    )

    print(
        "Number of columns:",
        len(final_df.columns)
    )

    print(
        "DataFrame shape:",
        final_df.shape
    )


    print(
        "\nFirst 5 rows:"
    )

    print(
        final_df.head()
    )


    hrv_columns = [
        "SDNN",
        "RMSSD",
        "LF",
        "HF"
    ]

    print(
        "\n"
        +
        "=" * 70
    )

    print(
        "HRV DIAGNOSTICS"
    )

    print(
        "=" * 70
    )


    print(
        "\nHRV non-NaN counts:"
    )

    print(
        final_df[
            hrv_columns
        ].notna().sum()
    )


    print(
        "\nHRV NaN percentages:"
    )

    print(
        (
            final_df[
                hrv_columns
            ]
            .isna()
            .mean()
            *
            100
        ).round(2)
    )


    print(
        "\nHRV descriptive statistics:"
    )

    print(
        final_df[
            hrv_columns
        ].describe()
    )


    print(
        "\nColumns:"
    )

    for i, column in enumerate(
        final_df.columns,
        start=1
    ):

        print(
            i,
            column
        )