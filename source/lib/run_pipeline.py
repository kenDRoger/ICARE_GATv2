import argparse
import logging
import multiprocessing
import numpy as np
import pandas as pd
import wfdb
from pathlib import Path

import data.preprocess as pp
import data.recording_qc as qc


PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = PROJECT_ROOT / 'data' / 'raw' / 'training'
LATE_RAW_DIR = PROJECT_ROOT / 'data' / 'raw' / 'training_late'
LATE_POOL_WORKERS = 1
METADATA_FILE = PROJECT_ROOT / 'data' / 'processed' / 'metadata.csv'
PROCESSED_DIR = PROJECT_ROOT / 'data' / 'processed_approach_b_v1'
LATE_CANDIDATES_CSV = PROJECT_ROOT / 'data' / 'raw' / 'late_window_candidates_s3.csv'
LOG_FILE = PROCESSED_DIR / 'logs' / 'run_pipeline.log'

TARGET_FS = 256
REQUIRED_MINUTES = 5
REQUIRED_SECONDS = REQUIRED_MINUTES * 60
MAX_MISSING_RATIO = 0.30
WINDOW_STEP_MINUTES = 5

STANDARD_EEG_CHANNELS = [
    'Fp1', 'Fp2', 'F3', 'F4', 'C3', 'C4', 'P3', 'P4',
    'O1',  'O2',  'F7', 'F8', 'T3', 'T4', 'T5', 'T6',
    'Fz',  'Cz',  'Pz'
]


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

def _preprocess_window(raw_eeg, raw_ecg, eeg_mask, ecg_mask, orig_fs, outcome_label, output_file, offset_minutes):
    masked_raw_eeg, _ = pp.handle_missing_data_and_mask(raw_eeg, fs=orig_fs, max_gap_ms=19.5)
    masked_raw_ecg, _ = pp.handle_missing_data_and_mask(raw_ecg, fs=orig_fs, max_gap_ms=19.5)

    combined_mask = np.vstack((eeg_mask, ecg_mask))

    log.debug(f"Resampling from {orig_fs} Hz to {TARGET_FS} Hz...")
    resampled_eeg = pp.standardize_sampling_rate(masked_raw_eeg, orig_fs, TARGET_FS)
    resampled_ecg = pp.standardize_sampling_rate(masked_raw_ecg, orig_fs, TARGET_FS)

    num_samples = resampled_eeg.shape[1]
    mask_indices = np.linspace(0, combined_mask.shape[1] - 1, num_samples).astype(int)
    resampled_mask = combined_mask[:, mask_indices]

    log.debug("Applying Butterworth bandpass filters...")
    filtered_eeg = pp.apply_butterworth_filter(resampled_eeg, fs=TARGET_FS, modality='EEG')
    filtered_ecg = pp.apply_butterworth_filter(resampled_ecg, fs=TARGET_FS, modality='ECG')

    log.debug("Normalizing EEG amplitude across channels...")
    filtered_eeg = pp.normalize_eeg_amplitude(filtered_eeg)

    log.debug("Preserving filtered normalized EEG without ICA rejection; artifact status unresolved.")
    arrays = dict(eeg_clean=filtered_eeg, ecg_clean=filtered_ecg,
                  channel_names=np.array(STANDARD_EEG_CHANNELS + ['ECG']),
                  sampling_rate=np.array([TARGET_FS]), missing_mask=resampled_mask,
                  outcome_label=np.array([int(outcome_label)]))
    quality = qc.signal_quality(filtered_eeg, resampled_mask)
    qc.validate_quality(quality)
    quality['native_EEG_counts'] = qc.mask_counts(eeg_mask, raw_eeg.shape)
    quality['native_ECG_counts'] = qc.mask_counts(ecg_mask, raw_ecg.shape)
    quality['output_sha256'] = qc.save_output(output_file, arrays, outcome_label)
    quality['integrity_status'] = 'passed'
    return quality



def get_available_segments(patient_id):
    patient_folder = RAW_DIR / patient_id
    eeg_files = sorted(patient_folder.glob('*EEG.hea'))

    valid_pairs = []
    for eeg_hea in eeg_files:
        eeg_path = eeg_hea.with_suffix('')
        ecg_path = Path(str(eeg_path).replace('EEG', 'ECG'))
        if ecg_path.with_suffix('.hea').exists():
            valid_pairs.append((str(eeg_path), str(ecg_path)))

    return valid_pairs


def find_clean_window(eeg_record, ecg_record, eeg_indices, orig_fs):
    total_samples = eeg_record.p_signal.shape[0]
    required_samples = int(REQUIRED_SECONDS * orig_fs)
    window_step_samples = int(WINDOW_STEP_MINUTES * 60 * orig_fs)

    for offset_samples in range(0, total_samples - required_samples + 1, window_step_samples):
        window_end = offset_samples + required_samples

        raw_eeg = eeg_record.p_signal[offset_samples:window_end, eeg_indices].T
        raw_ecg = ecg_record.p_signal[offset_samples:window_end, 0:1].T

        _, eeg_mask = pp.handle_missing_data_and_mask(raw_eeg, fs=orig_fs, max_gap_ms=19.5)
        _, ecg_mask = pp.handle_missing_data_and_mask(raw_ecg, fs=orig_fs, max_gap_ms=19.5)

        counts = qc.mask_counts(eeg_mask, raw_eeg.shape)
        qc.mask_counts(ecg_mask, raw_ecg.shape)
        log.debug("Native EEG missing=%s total=%s fraction=%.17g offset=%s",
                  counts['missing'], counts['total'], counts['fraction'], offset_samples)
        if qc.eligible(eeg_mask, raw_eeg.shape):
            offset_minutes = offset_samples / (orig_fs * 60)
            return raw_eeg, raw_ecg, eeg_mask, ecg_mask, offset_minutes

    return None


def _process_attempt(patient_id, outcome_label, window):
    patient_id = str(int(patient_id)).zfill(4)
    root = Path(PROCESSED_DIR)
    if root.resolve() == METADATA_FILE.parent.resolve():
        raise ValueError('Historical output directory is prohibited')
    ledger = root / 'attempts' / f'{patient_id}_{window}.json'
    if ledger.exists():
        raise FileExistsError(f'Attempt already recorded: {ledger}')
    entry = dict(patient_id=patient_id, window=window, outcome_label=int(outcome_label) if outcome_label in (0, 1) else None,
                 selection_status='not_selected', integrity_status='not_assessed',
                 signal_qc_status='not_assessable', artifact_status='unresolved',
                 diagnostic_warnings=[], temporal_warnings=[], downstream_permission='not_authorized',
                 preprocessing_version=qc.VERSION, policy_version=qc.POLICY, source=None)
    selected = False
    phase = 'source_structure'
    try:
        if outcome_label not in (0, 1):
            raise ValueError('missing_or_invalid_outcome_label')
        segments = (get_available_segments if window == 'early' else get_available_late_segments)(patient_id)
        if not segments:
            entry['selection_status'] = 'no_available_pair'
        for eeg_path, ecg_path in segments:
            eeg, ecg = wfdb.rdrecord(eeg_path), wfdb.rdrecord(ecg_path)
            indices = qc.validate_pair(eeg, ecg, STANDARD_EEG_CHANNELS)
            result = find_clean_window(eeg, ecg, indices, eeg.fs)
            if result is None:
                continue
            selected = True
            raw_eeg, raw_ecg, em, cm, offset = result
            start = int(round(offset * 60 * eeg.fs))
            entry['source'] = dict(eeg=Path(eeg_path).name, ecg=Path(ecg_path).name,
                                   eeg_path=str(eeg_path), ecg_path=str(ecg_path),
                                   start=start, end=start+raw_eeg.shape[1], fs=eeg.fs)
            entry['selection_status'] = 'selected'
            phase = 'processing_or_publication'
            name = f'ICARE_{patient_id}' + ('_late' if window == 'late' else '') + '.npz'
            output = root / name
            quality = _preprocess_window(raw_eeg, raw_ecg, em, cm, eeg.fs, outcome_label, output, offset)
            entry.update(quality)
            entry['output'] = str(output)
            qc.publish_json(root / 'qc' / (name + '.json'), entry)
            break
        else:
            if segments: entry['selection_status'] = 'no_eligible_window'
    except Exception as exc:
        if isinstance(exc, qc.IntegrityError):
            phase = 'output_integrity'
        entry['error'] = type(exc).__name__ + ': ' + str(exc)
        entry['reason_codes'] = [phase + '_failure']
        entry['integrity_status'] = 'failed' if selected else 'not_assessed'
        entry['downstream_permission'] = 'hold_error'
        if not selected: entry['selection_status'] = 'source_structural_error'
        log.exception("Attempt failed; no replacement: %s %s", patient_id, window)
    qc.publish_json(ledger, entry)
    return entry.get('integrity_status') == 'passed' and 'error' not in entry


def process_patient(patient_id, outcome_label):
    return _process_attempt(patient_id, outcome_label, 'early')


def batch_execute():
    log.info("EARLY WINDOW BATCH EXECUTION")

    if not METADATA_FILE.exists():
        log.error(f"Metadata file not found at {METADATA_FILE}. Run download.py first.")
        return

    df_meta = pd.read_csv(METADATA_FILE)
    total = len(df_meta)
    success_count = 0

    for _, row in df_meta.iterrows():
        pid_str = str(int(row['patient_id'])).zfill(4)
        if process_patient(pid_str, row['outcome_label']):
            success_count += 1

    log.info(f"Early window complete: {success_count}/{total} patients processed successfully.")

def get_available_late_segments(patient_id):
    patient_folder = LATE_RAW_DIR / patient_id
    eeg_files = sorted(patient_folder.glob('*EEG.hea'))

    valid_pairs = []
    for eeg_hea in eeg_files:
        eeg_path = eeg_hea.with_suffix('')
        ecg_path = Path(str(eeg_path).replace('EEG', 'ECG'))
        if ecg_path.with_suffix('.hea').exists():
            valid_pairs.append((str(eeg_path), str(ecg_path)))

    return valid_pairs


def process_patient_late(patient_id, outcome_label):
    return _process_attempt(patient_id, outcome_label, 'late')


def batch_execute_late():
    log.info("LATE WINDOW BATCH EXECUTION")

    if not LATE_CANDIDATES_CSV.exists():
        log.error(f"Late candidates CSV not found at {LATE_CANDIDATES_CSV}. Provide the late-window candidates manifest first.")
        return

    if not METADATA_FILE.exists():
        log.error(f"Metadata file not found at {METADATA_FILE}.")
        return

    df_meta = pd.read_csv(METADATA_FILE, dtype=str)
    outcome_map = {
        str(row['patient_id']).zfill(4): int(row['outcome_label'])
        for _, row in df_meta.iterrows()
    }

    df_candidates = pd.read_csv(LATE_CANDIDATES_CSV, dtype=str)

    patient_ids = sorted(df_candidates['patient_id'].str.zfill(4).unique())

    total = len(patient_ids)
    success_count = 0

    pool_args = [(pid, outcome_map.get(pid))
                 for pid in patient_ids
                 if outcome_map.get(pid) is not None]
    for pid in patient_ids:
        if outcome_map.get(pid) is None:
            _process_attempt(pid, None, 'late')
    skipped = total - len(pool_args)
    if skipped:
        log.warning(f"{skipped} patient(s) not found in metadata; skipping.")

    results = [_late_worker(args) for args in pool_args]
    success_count = sum(1 for r in results if r)

    log.info(f"Late window complete: {success_count}/{total} patients processed successfully.")


def _late_worker(args):
    pid, outcome_label = args
    try:
        return process_patient_late(pid, outcome_label)
    except Exception:
        log.exception("Late window failed for patient %s", pid)
        return False

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="I-CARE preprocessing pipeline")
    parser.add_argument(
        '--mode',
        choices=['early', 'late', 'both'],
        default='both',
        help="Which window to process: early, late, or both (default)"
    )
    parser.add_argument('--output-dir', type=Path, default=PROCESSED_DIR)
    args = parser.parse_args()
    PROCESSED_DIR = args.output_dir
    if PROCESSED_DIR.resolve() == METADATA_FILE.parent.resolve():
        parser.error('Historical output directory is prohibited')
    LOG_FILE = PROCESSED_DIR / 'logs' / 'run_pipeline.log'

    setup_logging()

    if args.mode in ('early', 'both'):
        batch_execute()
    if args.mode in ('late', 'both'):
        batch_execute_late()

    qc.dataset_manifest(PROCESSED_DIR)
