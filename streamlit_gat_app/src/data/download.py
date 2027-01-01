import os
import re
import logging
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import boto3
from botocore.exceptions import ClientError
from botocore.config import Config
import pandas as pd

PROJECT_ROOT        = Path(__file__).resolve().parents[3]
DOWNLOAD_DIR        = PROJECT_ROOT / 'data' / 'raw'
PROCESSED_DIR       = PROJECT_ROOT / 'data' / 'processed'
LIST_PATH           = DOWNLOAD_DIR / 'valid_patients.txt'
METADATA_FILE       = PROCESSED_DIR / 'metadata.csv'
LATE_CANDIDATES_CSV = DOWNLOAD_DIR / 'late_window_candidates_s3.csv'
# Extra 24-48h segments for patients whose first two late candidates had no clean window
LATE_SUPPLEMENTAL_CSV = DOWNLOAD_DIR / 'late_window_candidates_supplemental.csv'
LATE_TRAINING_DIR   = DOWNLOAD_DIR / 'training_late'
LOG_FILE            = PROJECT_ROOT / 'logs' / 'download.log'

TEST_SAMPLE_SIZE = None  # Set to an integer to limit to a test batch, None for full run
MAX_PAIRS        = 2     # Max EEG/ECG segment pairs to download per patient
MAX_WORKERS      = 4     # Concurrent patient downloads

# Early-window segments the study used that the first-MAX_PAIRS rule can miss.
# Segments already picked by that rule are not downloaded twice.
EXTRA_EARLY_SEGMENTS = {
    '0320': ['0320_003_018'],
    '0358': ['0358_019_042'],
    '0391': ['0391_004_024'],
    '0395': ['0395_006_017'],
    '0784': ['0784_008_037'],
    '0804': ['0804_019_030'],
    '0917': ['0917_003_019'],
}

S3_PREFIX   = 'ICARE_train/training'
AWS_PROFILE = 'physionet'
AWS_REGION  = 'us-east-1'


def _get_s3_bucket():
    """
    Returns an S3 client and the bucket name (access point alias).
    Reads BDSP_S3_ACCESS_POINT_ALIAS from the environment — never hardcoded.
    """
    alias = os.environ.get('BDSP_S3_ACCESS_POINT_ALIAS')
    if not alias:
        raise EnvironmentError(
            "BDSP_S3_ACCESS_POINT_ALIAS environment variable is not set. "
            "Set it to your BDSP S3 access point alias before running."
        )
    session = boto3.Session(profile_name=AWS_PROFILE, region_name=AWS_REGION)
    client  = session.client('s3', config=Config(retries={'max_attempts': 5, 'mode': 'adaptive'}))
    return client, alias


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
    logging.getLogger('urllib3').setLevel(logging.WARNING)
    logging.getLogger('botocore').setLevel(logging.WARNING)
    logging.getLogger('boto3').setLevel(logging.WARNING)
    logging.getLogger('s3transfer').setLevel(logging.WARNING)


log = logging.getLogger(__name__)


def initialize_workspace():
    """Ensures the raw and processed data directories exist."""
    log.info("DATA INGESTION INITIALIZATION")
    (DOWNLOAD_DIR / 'training').mkdir(parents=True, exist_ok=True)
    LATE_TRAINING_DIR.mkdir(parents=True, exist_ok=True)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    log.info(f"Workspace verified: {DOWNLOAD_DIR}")
    log.info(f"Workspace verified: {PROCESSED_DIR}")


def scrape_patient_files(pid):
    """Lists available EEG/ECG record names for a patient from S3."""
    client, bucket = _get_s3_bucket()
    prefix = f"{S3_PREFIX}/{pid}/"
    records = []

    try:
        paginator = client.get_paginator('list_objects_v2')
        for page in paginator.paginate(Bucket=bucket, Prefix=prefix):
            for obj in page.get('Contents', []):
                key = obj['Key']
                if key.endswith('.hea') and ('EEG' in key or 'ECG' in key):
                    record = key.split('/')[-1].replace('.hea', '')
                    records.append(record)
    except ClientError as e:
        code = e.response['Error']['Code']
        log.error(f"S3 listing failed for patient {pid} (code {code}): {e}")
        return []

    return records


def scrape_cpc_score(pid):
    """Fetches the patient clinical text file from S3 and extracts the CPC score."""
    client, bucket = _get_s3_bucket()
    key = f"{S3_PREFIX}/{pid}/{pid}.txt"

    try:
        resp = client.get_object(Bucket=bucket, Key=key)
        text = resp['Body'].read().decode('utf-8')
        match = re.search(r'CPC[\s:]*(\d)', text, re.IGNORECASE)
        return int(match.group(1)) if match else None
    except ClientError as e:
        code = e.response['Error']['Code']
        log.error(f"Failed to fetch CPC data for patient {pid} (code {code})")
        return None


def _download_file(file_name, output_path, s3_key):
    """
    Downloads a single file from S3 into a .tmp file then renames on success.
    The output file only exists if the download fully completed, so a killed
    or interrupted run will not leave a corrupt file that gets silently skipped.
    """
    temp_path = output_path.with_suffix(output_path.suffix + '.tmp')

    if output_path.exists():
        log.debug(f"[SKIP] {file_name} already exists.")
        return True

    log.info(f"Downloading {file_name}...")
    client, bucket = _get_s3_bucket()

    try:
        client.download_file(bucket, s3_key, str(temp_path))
        os.rename(temp_path, output_path)
        log.debug(f"Saved {file_name}.")
        return True
    except ClientError as e:
        code = e.response['Error']['Code']
        log.error(f"Download failed for {file_name} (S3 code {code}). Cleaning up.")
    except Exception as e:
        log.error(f"Download failed for {file_name}: {e}. Cleaning up.")

    if temp_path.exists():
        temp_path.unlink()
    return False


def _download_patient(pid):
    """
    Downloads EEG/ECG segment pairs for a single patient (early window).
    Designed to run concurrently — all state is local to this function.
    Returns (pid, failed_files).
    """
    log.info(f"--- Processing patient {pid} ---")

    patient_dl_dir = DOWNLOAD_DIR / 'training' / pid
    patient_dl_dir.mkdir(parents=True, exist_ok=True)

    records = scrape_patient_files(pid)
    if not records:
        log.warning(f"No records found for patient {pid}. Skipping.")
        return pid, []

    records_sorted = sorted(records)
    eeg_candidates = [r for r in records_sorted if 'EEG' in r]

    target_records = []
    pairs_found = 0
    for eeg in eeg_candidates:
        if pairs_found >= MAX_PAIRS:
            break
        ecg = eeg.replace('EEG', 'ECG')
        if ecg in records_sorted:
            target_records.extend([eeg, ecg])
            pairs_found += 1

    for base in EXTRA_EARLY_SEGMENTS.get(pid, []):
        eeg, ecg = f"{base}_EEG", f"{base}_ECG"
        if eeg in records_sorted and ecg in records_sorted:
            if eeg not in target_records:
                target_records.extend([eeg, ecg])
                pairs_found += 1
        else:
            log.warning(f"Extra segment {base} not found on S3 for patient {pid}.")

    if not target_records:
        log.warning(f"No matching EEG/ECG pairs found for patient {pid}. Skipping.")
        return pid, []

    log.debug(f"Patient {pid}: {pairs_found} pair(s) queued for download.")

    failed_files = []
    for record_name in target_records:
        for ext in ('.hea', '.mat'):
            file_name   = f"{record_name}{ext}"
            output_path = patient_dl_dir / file_name
            s3_key      = f"{S3_PREFIX}/{pid}/{file_name}"
            if not _download_file(file_name, output_path, s3_key):
                failed_files.append(file_name)

    if failed_files:
        log.warning(f"Patient {pid} incomplete — {len(failed_files)} file(s) failed: {failed_files}")

    return pid, failed_files


def _download_late_patient(pid, records):
    """
    Downloads the specified late-window EEG/ECG records for a single patient.
    Records is a list of (eeg_record, ecg_record) tuples from the candidates CSV.
    Designed to run concurrently — all state is local to this function.
    Returns (pid, failed_files).
    """
    log.info(f"--- Late window: patient {pid} ---")

    patient_dl_dir = LATE_TRAINING_DIR / pid
    patient_dl_dir.mkdir(parents=True, exist_ok=True)

    failed_files = []
    for eeg_record, ecg_record in records:
        for record_name in (eeg_record, ecg_record):
            for ext in ('.hea', '.mat'):
                file_name   = f"{record_name}{ext}"
                output_path = patient_dl_dir / file_name
                s3_key      = f"{S3_PREFIX}/{pid}/{file_name}"
                if not _download_file(file_name, output_path, s3_key):
                    failed_files.append(file_name)

    if failed_files:
        log.warning(f"Patient {pid} late window incomplete — {len(failed_files)} file(s) failed: {failed_files}")

    return pid, failed_files


def download_batch():
    """
    Reads the pre-filtered patient list, downloads EEG/ECG segment pairs
    concurrently, then generates metadata.csv with CPC labels.
    """
    if not LIST_PATH.exists():
        log.error(f"Patient list not found at {LIST_PATH}. Aborting.")
        return

    with open(LIST_PATH, encoding='utf-8') as f:
        patient_ids = [line.strip() for line in f if line.strip()]

    log.info(f"Loaded {len(patient_ids)} pre-filtered patients from {LIST_PATH}.")

    if TEST_SAMPLE_SIZE is not None:
        patient_ids = patient_ids[:TEST_SAMPLE_SIZE]
        log.info(f"TEST_SAMPLE_SIZE={TEST_SAMPLE_SIZE}: limiting run to {len(patient_ids)} patients.")

    completed = 0
    incomplete_patients = []
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        futures = {executor.submit(_download_patient, pid): pid for pid in patient_ids}
        for future in as_completed(futures):
            try:
                pid, failed_files = future.result()
                if failed_files:
                    incomplete_patients.append(pid)
            except Exception as e:
                pid = futures[future]
                log.error(f"Unexpected error downloading patient {pid}: {e}", exc_info=True)
                incomplete_patients.append(pid)
            completed += 1
            log.info(f"Progress: {completed}/{len(patient_ids)} patients completed.")

    if incomplete_patients:
        log.warning(f"{len(incomplete_patients)} patient(s) had download failures: {incomplete_patients}")
    else:
        log.info("All patients downloaded successfully.")

    log.info("Generating metadata with clinical labels...")

    # Labels come from each patient's clinical .txt on S3, independent of whether
    # the EEG/ECG download succeeded, so metadata always covers the full cohort.
    metadata_records = []
    for pid in patient_ids:
        cpc = scrape_cpc_score(pid)
        if cpc is not None:
            label = 0 if cpc <= 2 else 1
            metadata_records.append({
                'patient_id':    int(pid),  # stored unpadded (284), matching the team convention
                'cpc_score':     cpc,
                'outcome_label': label,
            })
        else:
            log.warning(f"No CPC score found for patient {pid}. Excluded from metadata.")

    df_meta = pd.DataFrame(metadata_records)
    df_meta.to_csv(METADATA_FILE, index=False)
    log.info(f"Metadata saved to {METADATA_FILE} ({len(df_meta)} patients).")
    log.info("Early window download complete.")


def download_late_batch():
    """
    Reads late_window_candidates.csv and downloads the specified EEG/ECG
    segment pairs into data/raw/training_late/ for late-window preprocessing.
    """
    if not LATE_CANDIDATES_CSV.exists():
        log.error(f"Late window candidates not found at {LATE_CANDIDATES_CSV}. This file ships with the repository.")
        return

    frames = [pd.read_csv(LATE_CANDIDATES_CSV, dtype=str)]
    if LATE_SUPPLEMENTAL_CSV.exists():
        frames.append(pd.read_csv(LATE_SUPPLEMENTAL_CSV, dtype=str))
    df = pd.concat(frames, ignore_index=True).drop_duplicates(subset=['patient_id', 'eeg_record'])
    log.info(f"Loaded {len(df)} late window candidate rows for {df['patient_id'].nunique()} patients.")

    patient_records = {}
    for _, row in df.iterrows():
        pid  = row['patient_id']
        pair = (row['eeg_record'], row['ecg_record'])
        patient_records.setdefault(pid, []).append(pair)

    patient_ids = sorted(patient_records.keys())

    completed = 0
    incomplete_patients = []
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        futures = {
            executor.submit(_download_late_patient, pid, patient_records[pid]): pid
            for pid in patient_ids
        }
        for future in as_completed(futures):
            try:
                pid, failed_files = future.result()
                if failed_files:
                    incomplete_patients.append(pid)
            except Exception as e:
                pid = futures[future]
                log.error(f"Unexpected error downloading late window for patient {pid}: {e}", exc_info=True)
                incomplete_patients.append(pid)
            completed += 1
            log.info(f"Late window progress: {completed}/{len(patient_ids)} patients completed.")

    if incomplete_patients:
        log.warning(f"{len(incomplete_patients)} patient(s) had late window download failures: {incomplete_patients}")
    else:
        log.info("All late window segments downloaded successfully.")

    log.info("Late window download complete.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="I-CARE data downloader")
    parser.add_argument(
        '--mode',
        choices=['early', 'late', 'both'],
        default='both',
        help="Which window to download: early (first segments), late (24-48h), or both (default)"
    )
    args = parser.parse_args()

    setup_logging()
    initialize_workspace()

    if args.mode in ('early', 'both'):
        download_batch()
    if args.mode in ('late', 'both'):
        download_late_batch()
