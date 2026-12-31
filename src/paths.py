import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_ROOT     = Path(__file__).resolve().parent

PROCESSED_DIR = PROJECT_ROOT / 'data' / 'processed'

SIGNAL_DIR = Path(os.environ.get('ICARE_SIGNAL_DIR', str(PROCESSED_DIR))).expanduser()
if not SIGNAL_DIR.is_absolute():
    SIGNAL_DIR = PROJECT_ROOT / SIGNAL_DIR
SIGNAL_DIR = SIGNAL_DIR.resolve()
SIGNAL_SOURCE = os.environ.get('ICARE_SIGNAL_SOURCE', 'legacy')
RAW_DIR       = PROJECT_ROOT / 'data' / 'raw' / 'training'
PARQUET_FILE  = PROCESSED_DIR / 'processed_data_v2.parquet'
METADATA_FILE = PROCESSED_DIR / 'metadata.csv'
MANIFEST_FILE = PROJECT_ROOT / 'data' / 'processed_approach_b_v2' / 'manifest_5d2f5d08eb0f4f299b18f7ddd775ed5d.json'

_results_env = os.environ.get('ICARE_RESULTS_DIR')
RESULTS_DIR = (Path(_results_env).expanduser() if _results_env
               else PROJECT_ROOT / 'results')
if not RESULTS_DIR.is_absolute():
    RESULTS_DIR = PROJECT_ROOT / RESULTS_DIR
RESULTS_DIR = RESULTS_DIR.resolve()

_CONN_ENV = os.environ.get('ICARE_CONNECTIVITY_DIR')
CONNECTIVITY_DIR = (Path(_CONN_ENV).expanduser() if _CONN_ENV
                    else RESULTS_DIR / 'connectivity')
if not CONNECTIVITY_DIR.is_absolute():
    CONNECTIVITY_DIR = PROJECT_ROOT / CONNECTIVITY_DIR
CONNECTIVITY_DIR = CONNECTIVITY_DIR.resolve()

CONFIG_DIR       = PROJECT_ROOT / 'config'
GRID_SPACE_FILE  = CONFIG_DIR / 'grid_space.json'
MODELS_DIR       = RESULTS_DIR / 'models'
PLOTS_DIR        = RESULTS_DIR / 'plots'
REPORTS_DIR      = RESULTS_DIR / 'reports'
HPO_DIR          = RESULTS_DIR / 'hpo'
PREDICTIONS_DIR  = RESULTS_DIR / 'predictions'
LOGS_DIR         = PROJECT_ROOT / 'logs'

def display_path(path):
    try:
        return str(Path(path).resolve().relative_to(PROJECT_ROOT.resolve()))
    except ValueError:
        return str(path)


def ensure_dirs():
    for p in (CONFIG_DIR, RESULTS_DIR, MODELS_DIR, PLOTS_DIR, REPORTS_DIR,
              HPO_DIR, CONNECTIVITY_DIR, PREDICTIONS_DIR, LOGS_DIR):
        p.mkdir(parents=True, exist_ok=True)