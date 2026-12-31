import os
import glob

import numpy as np



def find_npz_files(raw_dir):

    npz_files = sorted(
        glob.glob(
            os.path.join(
                raw_dir,
                "*.npz"
            )
        )
    )

    if not npz_files:

        raise FileNotFoundError(
            f"No .npz files found in "
            f"{os.path.abspath(raw_dir)}. "
            "Check RAW_DIR relative to the notebook's "
            "working directory."
        )

    return npz_files



def load_patient_npz(
    file_path,
    num_eeg_channels=19
):

    with np.load(
        file_path,
        allow_pickle=True
    ) as data:


        eeg = np.asarray(
            data["eeg_clean"]
        )


        ecg = np.asarray(
            data["ecg_clean"]
        ).squeeze()


        channel_names = np.asarray(
            data["channel_names"]
        ).ravel()[
            :num_eeg_channels
        ]


        fs = int(
            np.asarray(
                data["sampling_rate"]
            ).ravel()[0]
        )


        outcome_label = int(
            np.asarray(
                data["outcome_label"]
            ).ravel()[0]
        )


    if eeg.ndim != 2:

        raise ValueError(
            f"Expected eeg_clean to have shape "
            f"(channels, samples); "
            f"{os.path.basename(file_path)} "
            f"has shape {eeg.shape}."
        )

    if ecg.ndim != 1:

        raise ValueError(
            f"Expected ecg_clean to reduce to "
            f"one ECG channel; "
            f"{os.path.basename(file_path)} "
            f"has shape {ecg.shape}."
        )

    if fs <= 0:

        raise ValueError(
            f"Invalid sampling rate {fs} "
            f"in {file_path}."
        )


    filename = os.path.basename(
        file_path
    )

    patient_id = (
        os.path.splitext(filename)[0]
        .replace(
            "ICARE_",
            ""
        )
    )

    return {
        "patient_id": patient_id,
        "eeg": eeg,
        "ecg": ecg,
        "channel_names": channel_names,
        "fs": fs,
        "outcome_label": outcome_label
    }