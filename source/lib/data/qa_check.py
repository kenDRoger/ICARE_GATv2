import argparse
import logging
import numpy as np
import pandas as pd
from pathlib import Path

PROJECT_ROOT  = Path(__file__).resolve().parents[3]
PROCESSED_DIR = PROJECT_ROOT / 'data' / 'processed'
METADATA_FILE = PROCESSED_DIR / 'metadata.csv'
LOG_FILE      = PROJECT_ROOT / 'logs' / 'qa_check.log'


def setup_logging():
    LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.DEBUG,
        format='%(asctime)s [%(levelname)s] %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S',
        handlers=[
            logging.FileHandler(LOG_FILE, encoding='utf-8'),
            logging.StreamHandler(),
        ]
    )


log = logging.getLogger(__name__)


def _validate_npz(pid_str, npz_path, expected_label):
    if not npz_path.exists():
        log.warning(f"Missing output file: {npz_path.name}")
        return False

    try:
        data = np.load(npz_path)
        eeg  = data['eeg_clean']
        ecg  = data['ecg_clean']
        mask = data['missing_mask']

        assert eeg.shape[0] == 19, \
            f"EEG channel count mismatch: {eeg.shape[0]} != 19"
        assert ecg.shape[0] == 1, \
            f"ECG channel count mismatch: {ecg.shape[0]} != 1"
        assert eeg.shape[1] == ecg.shape[1] == mask.shape[1], \
            "Timestep length mismatch across arrays"

        assert not np.isnan(eeg).any(), "NaN values in EEG"
        assert not np.isinf(eeg).any(), "Inf values in EEG"
        assert not np.isnan(ecg).any(), "NaN values in ECG"
        assert not np.isinf(ecg).any(), "Inf values in ECG"

        assert set(np.unique(mask)).issubset({0, 1}), \
            f"Unexpected mask values: {np.unique(mask)}"

        outcome_in_file = int(data['outcome_label'][0])
        assert outcome_in_file == expected_label, \
            f"Label mismatch: file={outcome_in_file}, metadata={expected_label}"

        missing_ratio = 1.0 - (np.sum(mask) / mask.size)
        log.debug(f"{npz_path.name}: timesteps={eeg.shape[1]}, missing={missing_ratio:.2%}")

        if missing_ratio > 0.90:
            log.warning(f"{npz_path.name}: >90% missing data ({missing_ratio:.2%}).")

        log.info(f"{npz_path.name}: QA passed.")
        return True

    except AssertionError as e:
        log.error(f"{npz_path.name}: QA FAILED — {e}")
        return False


def run_quality_assurance(mode='early'):
    if not METADATA_FILE.exists():
        log.error("Metadata file not found. Run pipeline first.")
        return

    df_meta  = pd.read_csv(METADATA_FILE)
    total    = len(df_meta)
    passed   = 0
    failed   = 0
    skipped  = 0

    label = 'LATE WINDOW' if mode == 'late' else 'EARLY WINDOW'
    log.info(f"QA CHECK — {label} ({total} patients)")

    for _, row in df_meta.iterrows():
        pid_str        = str(row['patient_id']).zfill(4)
        expected_label = int(row['outcome_label'])

        if mode == 'late':
            npz_path = PROCESSED_DIR / f'ICARE_{pid_str}_late.npz'
            if not npz_path.exists():
                log.debug(f"Patient {pid_str}: late .npz not yet generated, skipping.")
                skipped += 1
                continue
        else:
            npz_path = PROCESSED_DIR / f'ICARE_{pid_str}.npz'

        if _validate_npz(pid_str, npz_path, expected_label):
            passed += 1
        else:
            failed += 1

    if mode == 'late':
        log.info(
            f"QA complete: {passed} passed, {failed} failure(s), "
            f"{skipped} not yet generated (download/pipeline still running?)."
        )
    else:
        log.info(f"QA complete: {passed}/{total} passed, {failed} failure(s).")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="I-CARE QA check")
    parser.add_argument(
        '--mode',
        choices=['early', 'late', 'both'],
        default='early',
        help="Which window to validate: early (default), late, or both"
    )
    args = parser.parse_args()

    setup_logging()

    if args.mode in ('early', 'both'):
        run_quality_assurance(mode='early')
    if args.mode in ('late', 'both'):
        run_quality_assurance(mode='late')
