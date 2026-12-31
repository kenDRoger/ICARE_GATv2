import numpy as np
import pandas as pd
from pathlib import Path

PROJECT_ROOT  = Path(__file__).resolve().parents[3]
PROCESSED_DIR = PROJECT_ROOT / 'data' / 'processed'


def load_patient_data(patient_id, processed_dir=None):
    base_dir = Path(processed_dir) if processed_dir is not None else PROCESSED_DIR
    pid_str   = str(patient_id).zfill(4)
    file_path = base_dir / f'ICARE_{pid_str}.npz'

    if not file_path.exists():
        raise FileNotFoundError(
            f"Processed data not found for patient {pid_str} at {file_path}"
        )

    data = np.load(file_path)

    return {
        'eeg_clean':     data['eeg_clean'],
        'ecg_clean':     data['ecg_clean'],
        'channel_names': data['channel_names'],
        'fs':            int(data['sampling_rate'][0]),
        'mask':          data['missing_mask'],
        'outcome_label': int(data['outcome_label'][0]),
    }


def get_cohort_metadata(processed_dir=None):
    base_dir      = Path(processed_dir) if processed_dir is not None else PROCESSED_DIR
    metadata_path = base_dir / 'metadata.csv'

    if not metadata_path.exists():
        raise FileNotFoundError(f"Metadata file not found at {metadata_path}")

    return pd.read_csv(metadata_path)
