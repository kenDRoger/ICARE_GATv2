#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent
SOURCE_ROOT = Path(__file__).resolve().parent
LIB_DIR = SOURCE_ROOT / "lib"
CONFIG_DIR = SOURCE_ROOT / "config"


SIGNAL_DIR = PROJECT_ROOT / "data" / "processed_approach_b_v2"
SIGNAL_SOURCE = "approach_b_v2"
RESULTS_DIR = PROJECT_ROOT / "results" / "approach_b_v2"
CONNECTIVITY_DIR = PROJECT_ROOT / "results" / "connectivity"
LOGS_DIR = PROJECT_ROOT / "logs"

PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
PARQUET_FILE = PROCESSED_DIR / "processed_data_v2.parquet"
METADATA_FILE = PROCESSED_DIR / "metadata.csv"
RAW_DIR = PROJECT_ROOT / "data" / "raw" / "training"
LATE_RAW_DIR = PROJECT_ROOT / "data" / "raw" / "training_late"
LATE_CANDIDATES_CSV = PROJECT_ROOT / "data" / "raw" / "late_window_candidates_s3.csv"
MANIFEST_FILE = SIGNAL_DIR / "manifest_5d2f5d08eb0f4f299b18f7ddd775ed5d.json"

CANONICAL_CV_PLAN_FILE = PROJECT_ROOT / "results" / "reports" / "cv_plan_42.json"


GRID_SPACE_FILE = CONFIG_DIR / "grid_space.json"
RESNET_GRID_FILE = CONFIG_DIR / "resnet_tuned_grid.json"
RESNET_TUNED_GRID_FILE = RESNET_GRID_FILE

MODELS_DIR = RESULTS_DIR / "models"
PREDICTIONS_DIR = RESULTS_DIR / "predictions"
REPORTS_DIR = RESULTS_DIR / "reports"
HPO_DIR = RESULTS_DIR / "hpo"
PLOTS_DIR = RESULTS_DIR / "plots"


SEED = 42
DEVICE = "auto"
JOBS = 8
LATE_WINDOW = True
N_FOLDS = 10
HOLDOUT_FRACTION = 0.20

REPEATED_CV_FOLDS = 5
REPEATED_CV_REPEATS = 5
N_SPLITS = REPEATED_CV_FOLDS
N_REPEATS = REPEATED_CV_REPEATS

MODALITIES = ("eeg", "ecg", "eeg_ecg")
PRIMARY_MODALITY = "eeg_ecg"
PRIMARY_MODEL = "gat"
MODEL_NAMES = ("gat", "rf", "resnet")

REPORTED_ARMS = (
    "default_gat",
    "tuned_gat",
    "eeg_gat",
    "ecg_gat",
    "untuned_rf",
    "tuned_rf",
    "untuned_resnet",
    "tuned_resnet",
)


TARGET_FS = 256
REQUIRED_MINUTES = 5
REQUIRED_SECONDS = REQUIRED_MINUTES * 60
MAX_MISSING_RATIO = 0.30
WINDOW_STEP_MINUTES = 5
WINDOW_SECONDS = 10
NUM_EEG_CHANNELS = 19
HRV_LOOKBACK_SECONDS = 120
HRV_INTERPOLATION_FS = 4.0
MIN_RR_SECONDS = 0.30
MAX_RR_SECONDS = 2.00

DATA_DEFAULTS = {
    "target_fs": TARGET_FS,
    "required_minutes": REQUIRED_MINUTES,
    "max_missing_ratio": MAX_MISSING_RATIO,
    "window_step_minutes": WINDOW_STEP_MINUTES,
    "window_seconds": WINDOW_SECONDS,
    "num_eeg_channels": NUM_EEG_CHANNELS,
    "hrv_lookback_seconds": HRV_LOOKBACK_SECONDS,
    "hrv_interpolation_fs": HRV_INTERPOLATION_FS,
    "min_rr_seconds": MIN_RR_SECONDS,
    "max_rr_seconds": MAX_RR_SECONDS,
    "late_window": LATE_WINDOW,
}


GAT_TRIALS = 50
RF_TRIALS = 50
RESNET_TRIALS = 25
GAT_SEARCH = "optuna"

GAT_DEFAULT_CONFIG = {
    "in_channels": 8,
    "hidden": 64,
    "n_layers": 2,
    "n_heads": 4,
    "dropout": 0.2,
    "weighted": True,
    "edge_feature": False,
    "mil_heads": 0,
}

GAT_TRAIN_CONFIG = {
    "batch_size": 32,
    "lr": 1e-3,
    "weight_decay": 1e-4,
    "max_epochs": 200,
    "patience": 10,
    "artificial_mask_prob": 0.0,
    "sampler_seed": SEED,
    "num_workers": 0,
    "mil": False,
    "pos_weight": None,
    "label_smoothing": 0.0,
    "focal_gamma": 0.0,
    "dropedge_p": 0.0,
    "swa_epochs": 0,
}
GAT_BASELINE_TRAIN_CONFIG = dict(GAT_TRAIN_CONFIG)
GAT_HPO_TRAIN_FIXED = {"patience": 10}

GAT_TOPOLOGY = {
    "mode": "topk",
    "k": 5,
    "threshold": 0.0,
    "directed": True,
    "weighted": True,
}

TE_PARAMS = {"q": 3, "stride": 4}

GAT_HPO_DEFAULTS = {
    "model": "gat",
    "search": GAT_SEARCH,
    "modality": PRIMARY_MODALITY,
    "seed": SEED,
    "trials": GAT_TRIALS,
    "folds": N_FOLDS,
    "late_window": LATE_WINDOW,
    "jobs": JOBS,
    "device": DEVICE,
    "study_name": "gat_cv",
    "topology": GAT_TOPOLOGY,
    "te_params": TE_PARAMS,
    "train_fixed": GAT_HPO_TRAIN_FIXED,
}


RF_DEFAULT_CONFIG = {
    "n_estimators": 300,
    "max_depth": None,
    "min_samples_leaf": 1,
    "class_weight": None,
    "weighted_sampling": True,
    "random_state": SEED,
    "n_jobs": -1,
}

RF_TUNED_SEARCH_SPACE = {
    "n_estimators": {"type": "int", "low": 100, "high": 600, "step": 100},
    "max_depth": {"type": "int", "low": 3, "high": 30},
    "min_samples_leaf": {"type": "int", "low": 1, "high": 20, "log": True},
    "min_samples_split": {"type": "int", "low": 2, "high": 20, "log": True},
    "max_features": {
        "type": "categorical",
        "choices": ["sqrt", "log2", 0.3, 0.6],
    },
}

RF_HOLD_DEFAULTS = {
    "model": "rf",
    "modality": PRIMARY_MODALITY,
    "seed": SEED,
    "late_window": LATE_WINDOW,
    "n_jobs": JOBS,
    "target_fpr": 0.05,
    "search_space": RF_TUNED_SEARCH_SPACE,
    "trials": RF_TRIALS,
    "folds": N_FOLDS,
}


RESNET_FIXED_CONFIG = {
    "channels": 32,
    "depth": 3,
    "kernel": 7,
    "dropout": 0.2,
    "lr": 1e-3,
    "epochs": 100,
    "patience": 10,
    "batch_size": 32,
}
RESNET_FIXED = dict(RESNET_FIXED_CONFIG)

RESNET_TUNED_CONFIG = {
    "model": "resnet_tuned",
    "modality": PRIMARY_MODALITY,
    "seed": SEED,
    "device": DEVICE,
    "trials": RESNET_TRIALS,
    "folds": N_FOLDS,
    "sampler": "tpe",
    "direction": "maximize",
    "study_name": "resnet_tuned_cv",
    "capacity": {
        "channels": 32,
        "depth": 3,
        "kernel": 7,
        "batch_size": 32,
        "epochs": 100,
        "patience": 10,
    },
    "search_space": [
        {"name": "lr", "type": "float", "low": 0.0005, "high": 0.003, "log": True},
        {"name": "dropout", "type": "float", "low": 0.1, "high": 0.3, "log": False},
        {
            "name": "weight_decay",
            "type": "categorical",
            "choices": [0.0, 0.0001, 0.001],
        },
    ],
    "pruner": {
        "type": "median",
        "n_startup_trials": 5,
        "n_warmup_steps": 1,
    },
}


EVAL_DEFAULTS = {
    "seed": SEED,
    "n_boot": 1000,
    "boot_seed": SEED,
    "val_thresh": "raw",
    "calibration_method": "rank",
    "target_fpr": 0.05,
}

INTERPRET_DEFAULTS = {
    "model": PRIMARY_MODEL,
    "modality": PRIMARY_MODALITY,
    "seed": SEED,
    "device": DEVICE,
    "jobs": JOBS,
    "k_grid": "2,4,6,8,10,15,20",
    "n_random": 10,
    "top_k_attention_arms": 5,
    "attribution_eeg_only_top_k": 10,
}

DIAGNOSTIC_DEFAULTS = {
    "seed": SEED,
    "device": DEVICE,
    "jobs": JOBS,
    "repeated_cv": {
        "folds": REPEATED_CV_FOLDS,
        "repeats": REPEATED_CV_REPEATS,
        "modalities": ("eeg", "ecg"),
        "modality_repeated_cv_jobs": 4,
    },
    "topology_controls": {
        "modalities": MODALITIES,
        "topologies": ("te_topk", "per_patient_te", "random_graph", "fully_connected"),
        "topology": GAT_TOPOLOGY,
    },
    "single_modality_ablation": {
        "modalities": ("eeg", "ecg"),
        "shared_params_from": "cv_gat_eeg_ecg",
        "topology": GAT_TOPOLOGY,
    },
    "te_evidence": {
        "patients": 50,
        "surrogates": 5,
        "seed": SEED,
        "kl_nonzero": 24,
        "flat_window_bandpower": True,
    },
}


STAGE_NAMES = (
    "01_data",
    "02_preprocess",
    "03_features",
    "04_connectivity",
    "05_cv",
    "06_hpo",
    "07_train",
    "08_evaluate",
    "09_statistics",
    "10_interpret",
    "11_diagnostics",
)

STAGE_DESCRIPTIONS = {
    "01_data": "Inspect local raw data presence and integrity; no S3 download.",
    "02_preprocess": "Preprocess early and late windows into the B2 signal layout.",
    "03_features": "Build the unified processed parquet and manifest.",
    "04_connectivity": "Precompute TE caches and cohort connectivity artifacts.",
    "05_cv": "Read and validate the canonical split plan only.",
    "06_hpo": "Run tuned GAT, tuned RF and tuned ResNet studies.",
    "07_train": "Train the eight reported model arms.",
    "08_evaluate": "Evaluate the eight reported model arms on the holdout.",
    "09_statistics": "Run downstream statistical and report scripts.",
    "10_interpret": "Run interpretability, occlusion, attention and attribution.",
    "11_diagnostics": "Run repeated CV, topology controls and ablations.",
}

HOLD_PLAN = {
    "default_gat": {"model": "gat", "modality": "eeg_ecg", "config": "default"},
    "tuned_gat": {"model": "gat", "modality": "eeg_ecg", "config": "tuned"},
    "eeg_gat": {"model": "gat", "modality": "eeg", "config": "shared_tuned"},
    "ecg_gat": {"model": "gat", "modality": "ecg", "config": "shared_tuned"},
    "untuned_rf": {"model": "rf", "modality": "eeg_ecg", "config": "default"},
    "tuned_rf": {"model": "rf", "modality": "eeg_ecg", "config": "tuned"},
    "untuned_resnet": {"model": "resnet", "modality": "eeg_ecg", "config": "default"},
    "tuned_resnet": {"model": "resnet", "modality": "eeg_ecg", "config": "tuned"},
}

HPO_STUDIES = {
    "gat": {
        "search": GAT_SEARCH,
        "trials": GAT_TRIALS,
        "folds": N_FOLDS,
        "modality": PRIMARY_MODALITY,
        "config": GRID_SPACE_FILE,
    },
    "rf": {
        "trials": RF_TRIALS,
        "folds": N_FOLDS,
        "modality": PRIMARY_MODALITY,
        "output": HPO_DIR / f"rf_tuned_s{SEED}.json",
    },
    "resnet": {
        "trials": RESNET_TRIALS,
        "folds": N_FOLDS,
        "modality": PRIMARY_MODALITY,
        "config": RESNET_GRID_FILE,
        "study_db": HPO_DIR / f"resnet_tuned_s{SEED}.db",
        "output": HPO_DIR / f"resnet_tuned_s{SEED}.json",
    },
}


PATHS = {
    "project_root": PROJECT_ROOT,
    "source_root": SOURCE_ROOT,
    "lib_dir": LIB_DIR,
    "config_dir": CONFIG_DIR,
    "signal_dir": SIGNAL_DIR,
    "results_dir": RESULTS_DIR,
    "connectivity_dir": CONNECTIVITY_DIR,
    "logs_dir": LOGS_DIR,
    "processed_dir": PROCESSED_DIR,
    "parquet_file": PARQUET_FILE,
    "metadata_file": METADATA_FILE,
    "raw_dir": RAW_DIR,
    "late_raw_dir": LATE_RAW_DIR,
    "late_candidates_csv": LATE_CANDIDATES_CSV,
    "manifest_file": MANIFEST_FILE,
    "canonical_cv_plan_file": CANONICAL_CV_PLAN_FILE,
    "grid_space_file": GRID_SPACE_FILE,
    "resnet_grid_file": RESNET_GRID_FILE,
    "models_dir": MODELS_DIR,
    "predictions_dir": PREDICTIONS_DIR,
    "reports_dir": REPORTS_DIR,
    "hpo_dir": HPO_DIR,
    "plots_dir": PLOTS_DIR,
}

DEFAULTS = {
    "seed": SEED,
    "device": DEVICE,
    "jobs": JOBS,
    "late_window": LATE_WINDOW,
    "n_folds": N_FOLDS,
    "holdout_fraction": HOLDOUT_FRACTION,
    "modalities": MODALITIES,
    "primary_modality": PRIMARY_MODALITY,
    "primary_model": PRIMARY_MODEL,
    "repeated_cv": {
        "folds": REPEATED_CV_FOLDS,
        "repeats": REPEATED_CV_REPEATS,
    },
    "hpo": {
        "gat_search": GAT_SEARCH,
        "gat_trials": GAT_TRIALS,
        "rf_trials": RF_TRIALS,
        "resnet_trials": RESNET_TRIALS,
    },
    "models": {
        "gat": {
            "default_config": GAT_DEFAULT_CONFIG,
            "train_config": GAT_TRAIN_CONFIG,
            "topology": GAT_TOPOLOGY,
            "te_params": TE_PARAMS,
            "hpo": GAT_HPO_DEFAULTS,
        },
        "rf": {
            "default_config": RF_DEFAULT_CONFIG,
            "tuned_search_space": RF_TUNED_SEARCH_SPACE,
            "hpo": RF_HOLD_DEFAULTS,
        },
        "resnet": {
            "fixed_config": RESNET_FIXED_CONFIG,
            "tuned_config": RESNET_TUNED_CONFIG,
        },
    },
    "data": DATA_DEFAULTS,
    "evaluation": EVAL_DEFAULTS,
    "interpretation": INTERPRET_DEFAULTS,
    "diagnostics": DIAGNOSTIC_DEFAULTS,
    "stages": STAGE_NAMES,
    "hold_plan": HOLD_PLAN,
    "hpo_studies": HPO_STUDIES,
}

ENV_VARS = {
    "PYTHONPATH": os.pathsep.join((str(LIB_DIR), str(SOURCE_ROOT))),
    "ICARE_SIGNAL_DIR": str(SIGNAL_DIR),
    "ICARE_SIGNAL_SOURCE": SIGNAL_SOURCE,
    "ICARE_RESULTS_DIR": str(RESULTS_DIR),
    "ICARE_CONNECTIVITY_DIR": str(CONNECTIVITY_DIR),
}


def artifact_paths(seed: int = SEED) -> dict:
    s = int(seed)
    tag = f"s{s}"

    paths = {
        "connectivity_cohort": CONNECTIVITY_DIR / "cohort_te.json",
        "cv_plan": CANONICAL_CV_PLAN_FILE,
        "hpo_summary": HPO_DIR / "hpo_summary_late.json",
        "hpo_gat_study_db": HPO_DIR / f"study_cv_s{s}_30b2411e_late.db",
        "hpo_rf_tuned_report": HPO_DIR / f"rf_tuned_s{s}.json",
        "hpo_resnet_tuned_report": HPO_DIR / f"resnet_tuned_s{s}.json",
        "hpo_resnet_tuned_db": HPO_DIR / f"resnet_tuned_s{s}.db",
        "cv_default_gat": REPORTS_DIR / f"default_gat_eeg_ecg_{tag}.json",
        "holdout_default_gat_npz": PREDICTIONS_DIR / f"holdout_default_gat_eeg_ecg_{tag}.npz",
        "holdout_default_gat_report": REPORTS_DIR / f"default_gat_eeg_ecg_{tag}.json",
        "val_default_gat_npz": PREDICTIONS_DIR / f"val_default_gat_eeg_ecg_{tag}.npz",
        "oof_default_gat_npz": PREDICTIONS_DIR / f"oof_default_gat_eeg_ecg_{tag}.npz",
        "model_default_gat_final": MODELS_DIR / f"gat_default_eeg_ecg_final_{tag}.pt",
        "log_default_gat_prefix": LOGS_DIR / f"default_gat_{tag}",
        "cv_gat_eeg_ecg": REPORTS_DIR / f"cv_gat_eeg_ecg_{tag}.json",
        "holdout_gat_eeg_ecg_npz": PREDICTIONS_DIR / f"holdout_gat_eeg_ecg_{tag}.npz",
        "holdout_gat_eeg_ecg_report": REPORTS_DIR / f"holdout_gat_eeg_ecg_{tag}.json",
        "val_gat_eeg_ecg_npz": PREDICTIONS_DIR / f"val_gat_eeg_ecg_{tag}.npz",
        "model_gat_eeg_ecg_final": MODELS_DIR / f"gat_eeg_ecg_final_{tag}.pt",
        "cv_gat_eeg": REPORTS_DIR / f"cv_gat_eeg_{tag}.json",
        "holdout_gat_eeg_npz": PREDICTIONS_DIR / f"holdout_gat_eeg_{tag}.npz",
        "holdout_gat_eeg_report": REPORTS_DIR / f"holdout_gat_eeg_{tag}.json",
        "val_gat_eeg_npz": PREDICTIONS_DIR / f"val_gat_eeg_{tag}.npz",
        "cv_gat_ecg": REPORTS_DIR / f"cv_gat_ecg_{tag}.json",
        "holdout_gat_ecg_npz": PREDICTIONS_DIR / f"holdout_gat_ecg_{tag}.npz",
        "holdout_gat_ecg_report": REPORTS_DIR / f"holdout_gat_ecg_{tag}.json",
        "val_gat_ecg_npz": PREDICTIONS_DIR / f"val_gat_ecg_{tag}.npz",
        "cv_rf_eeg_ecg": REPORTS_DIR / f"cv_rf_eeg_ecg_{tag}.json",
        "holdout_rf_eeg_ecg_npz": PREDICTIONS_DIR / f"holdout_rf_eeg_ecg_{tag}.npz",
        "holdout_rf_eeg_ecg_report": REPORTS_DIR / f"holdout_rf_eeg_ecg_{tag}.json",
        "val_rf_eeg_ecg_npz": PREDICTIONS_DIR / f"val_rf_eeg_ecg_{tag}.npz",
        "model_rf_eeg_ecg_final": MODELS_DIR / f"rf_eeg_ecg_final_{tag}.pt",
        "holdout_rf_tuned_eeg_ecg_npz": PREDICTIONS_DIR / f"holdout_rf_tuned_eeg_ecg_{tag}.npz",
        "holdout_rf_tuned_eeg_ecg_report": REPORTS_DIR / f"holdout_rf_tuned_eeg_ecg_{tag}.json",
        "val_rf_tuned_npz": PREDICTIONS_DIR / f"val_rf_tuned_eeg_ecg_{tag}.npz",
        "repeated_cv_rf_tuned": REPORTS_DIR / f"repeated_cv_rf_tuned_{tag}.json",
        "cv_resnet_eeg_ecg": REPORTS_DIR / f"cv_resnet_eeg_ecg_{tag}.json",
        "holdout_resnet_eeg_ecg_npz": PREDICTIONS_DIR / f"holdout_resnet_eeg_ecg_{tag}.npz",
        "holdout_resnet_eeg_ecg_report": REPORTS_DIR / f"holdout_resnet_eeg_ecg_{tag}.json",
        "val_resnet_eeg_ecg_npz": PREDICTIONS_DIR / f"val_resnet_eeg_ecg_{tag}.npz",
        "model_resnet_eeg_ecg_final": MODELS_DIR / f"resnet_eeg_ecg_final_{tag}.pt",
        "holdout_resnet_tuned_eeg_ecg_npz": PREDICTIONS_DIR / f"holdout_resnet_tuned_eeg_ecg_{tag}.npz",
        "val_resnet_tuned_eeg_ecg_npz": PREDICTIONS_DIR / f"val_resnet_tuned_eeg_ecg_{tag}.npz",
        "holdout_resnet_tuned_eeg_ecg_report": REPORTS_DIR / f"holdout_resnet_tuned_eeg_ecg_{tag}.json",
        "val_resnet_tuned_eeg_ecg_report": REPORTS_DIR / f"val_resnet_tuned_eeg_ecg_{tag}.json",
        "repeated_cv_resnet_tuned": REPORTS_DIR / f"repeated_cv_resnet_tuned_{tag}.json",
        "eval_default_gat": REPORTS_DIR / f"eval_default_gat_eeg_ecg_{tag}.json",
        "eval_gat_eeg_ecg": REPORTS_DIR / f"eval_gat_eeg_ecg_{tag}.json",
        "eval_gat_eeg": REPORTS_DIR / f"eval_gat_eeg_{tag}.json",
        "eval_gat_ecg": REPORTS_DIR / f"eval_gat_ecg_{tag}.json",
        "eval_rf_eeg_ecg": REPORTS_DIR / f"eval_rf_eeg_ecg_{tag}.json",
        "eval_rf_tuned": REPORTS_DIR / f"eval_rf_tuned_eeg_ecg_{tag}.json",
        "eval_resnet_eeg_ecg": REPORTS_DIR / f"eval_resnet_eeg_ecg_{tag}.json",
        "calibration_gat_eeg_ecg": REPORTS_DIR / f"calibration_gat_eeg_ecg_{tag}.json",
        "patients_gat_eeg_ecg_csv": PREDICTIONS_DIR / f"patients_gat_eeg_ecg_{tag}.csv",
        "patients_gat_eeg_ecg_json": PREDICTIONS_DIR / f"patients_gat_eeg_ecg_{tag}.json",
        "patients_gat_eeg_csv": PREDICTIONS_DIR / f"patients_gat_eeg_{tag}.csv",
        "patients_gat_ecg_csv": PREDICTIONS_DIR / f"patients_gat_ecg_{tag}.csv",
        "patients_rf_eeg_ecg_csv": PREDICTIONS_DIR / f"patients_rf_eeg_ecg_{tag}.csv",
        "patients_resnet_eeg_ecg_csv": PREDICTIONS_DIR / f"patients_resnet_eeg_ecg_{tag}.csv",
        "interpret_gat_eeg_ecg": REPORTS_DIR / f"interpret_gat_eeg_ecg_{tag}.json",
        "occlusion_gat_eeg_ecg": REPORTS_DIR / f"occlusion_gat_eeg_ecg_{tag}.json",
        "occlusion_edges_gat_eeg_ecg": REPORTS_DIR / f"occlusion_edges_gat_eeg_ecg_{tag}.csv",
        "edge_attention_means": REPORTS_DIR / f"edge_attention_means_{tag}.json",
        "attention_arms": REPORTS_DIR / f"attention_arms_{tag}.json",
        "ecg_feature_occlusion": REPORTS_DIR / f"ecg_feature_occlusion_{tag}.json",
        "attribution_eeg_only": REPORTS_DIR / f"attribution_eeg_only_{tag}.json",
        "reclassification": REPORTS_DIR / f"reclassification_{tag}.json",
        "stats_gat_eeg_ecg": REPORTS_DIR / f"stats_gat_eeg_ecg_{tag}.json",
        "tuning_default": REPORTS_DIR / f"tuning_default_{tag}.json",
        "holdout_diff_ci": REPORTS_DIR / f"holdout_diff_ci_{tag}.json",
        "holdout_diff_ci_tuned_rf": REPORTS_DIR / f"holdout_diff_ci_tuned_rf_{tag}.json",
        "holdout_auc_ci": REPORTS_DIR / f"holdout_auc_ci_{tag}.json",
        "confusion_counts": REPORTS_DIR / f"confusion_counts_{tag}.json",
        "patient_threshold_status": REPORTS_DIR / f"patient_threshold_status_{tag}.json",
        "mcnemar": REPORTS_DIR / f"mcnemar_{tag}.json",
        "clopper_pearson": REPORTS_DIR / f"clopper_pearson_{tag}.json",
        "prob_overlap": REPORTS_DIR / f"prob_overlap_{tag}.json",
        "fidelity_effect_size": REPORTS_DIR / f"fidelity_effect_size_{tag}.json",
        "error_case_profile": REPORTS_DIR / f"error_case_profile_{tag}.json",
        "challenge_score_check": REPORTS_DIR / f"challenge_score_check_{tag}.json",
        "modality_probability_spread": REPORTS_DIR / f"modality_probability_spread_{tag}.json",
        "training_diagnostics": REPORTS_DIR / f"training_diagnostics_{tag}.json",
        "repeated_cv_gat": REPORTS_DIR / f"repeated_cv_{tag}.json",
        "repeated_cv_default_gat": REPORTS_DIR / f"repeated_cv_default_{tag}.json",
        "repeated_cv_eeg": REPORTS_DIR / f"repeated_cv_eeg_{tag}.json",
        "repeated_cv_ecg": REPORTS_DIR / f"repeated_cv_ecg_{tag}.json",
        "repeated_cv_rf": REPORTS_DIR / f"repeated_cv_rf_{tag}.json",
        "repeated_cv_resnet": REPORTS_DIR / f"repeated_cv_resnet_{tag}.json",
        "per_patient_graph": REPORTS_DIR / f"per_patient_graph_{tag}.json",
        "te_distribution": REPORTS_DIR / f"te_distribution_{tag}.json",
        "te_surrogates": REPORTS_DIR / f"te_surrogates_{tag}.json",
        "te_masked_segments": REPORTS_DIR / f"te_masked_segments_{tag}.json",
        "te_kl_sensitivity": REPORTS_DIR / f"te_kl_sensitivity_{tag}.json",
        "te_epoch_length": REPORTS_DIR / f"te_epoch_length_{tag}.json",
        "flat_window_bandpower_audit_json": REPORTS_DIR / f"flat_window_bandpower_audit_{tag}.json",
        "flat_window_bandpower_audit_csv": REPORTS_DIR / f"flat_window_bandpower_audit_{tag}.csv",
        "plot_te_distribution": PLOTS_DIR / f"te_distribution_{tag}.png",
        "plot_te_sparsity": PLOTS_DIR / "te_sparsity.png",
        "plot_calibration_gat_eeg_ecg": PLOTS_DIR / f"calibration_gat_eeg_ecg_{tag}.png",
    }
    return paths


ARTIFACTS = artifact_paths(SEED)


def apply_environment(env=None) -> dict:
    target = os.environ if env is None else env
    target.update(ENV_VARS)
    for path in (SOURCE_ROOT, LIB_DIR):
        value = str(path)
        if value not in sys.path:
            sys.path.insert(0, value)
    return dict(ENV_VARS)


def format_plan(seed: int = SEED) -> str:
    lines = [
        "Approach-B v2 defaults",
        f"  project_root: {PROJECT_ROOT}",
        f"  source_root : {SOURCE_ROOT}",
        f"  lib_dir     : {LIB_DIR}",
        "",
        "Environment",
    ]
    lines.extend(f"  {key}={value}" for key, value in ENV_VARS.items())
    lines.extend(
        [
            "",
            "Paths",
            f"  signal_dir      : {SIGNAL_DIR}",
            f"  signal_source   : {SIGNAL_SOURCE}",
            f"  results_dir     : {RESULTS_DIR}",
            f"  connectivity_dir: {CONNECTIVITY_DIR}",
            f"  logs_dir        : {LOGS_DIR}",
            f"  parquet_file    : {PARQUET_FILE}",
            f"  raw_dir         : {RAW_DIR}",
            f"  late_raw_dir    : {LATE_RAW_DIR}",
            f"  manifest_file   : {MANIFEST_FILE}",
            f"  grid_space_file : {GRID_SPACE_FILE}",
            f"  resnet_grid_file: {RESNET_GRID_FILE}",
            "",
            "Fixed defaults",
            f"  seed={seed} device={DEVICE} jobs={JOBS} late_window={LATE_WINDOW}",
            f"  n_folds={N_FOLDS} holdout_fraction={HOLDOUT_FRACTION}",
            f"  repeated_cv={REPEATED_CV_REPEATS}x{REPEATED_CV_FOLDS}",
            f"  trials: gat={GAT_TRIALS} rf={RF_TRIALS} resnet={RESNET_TRIALS}",
            f"  modalities={MODALITIES}",
            "",
            "Model arms",
        ]
    )
    for arm in REPORTED_ARMS:
        spec = HOLD_PLAN[arm]
        lines.append(
            f"  {arm}: model={spec['model']} modality={spec['modality']} config={spec['config']}"
        )
    lines.extend(["", "Stages"])
    for stage in STAGE_NAMES:
        lines.append(f"  {stage}: {STAGE_DESCRIPTIONS[stage]}")
    lines.extend(
        [
            "",
            f"Expected artifact roles: {len(artifact_paths(seed))}",
            "Dry run: no files written, no environment changed.",
        ]
    )
    return "\n".join(lines)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="Print Approach-B v2 source-runner defaults and plan."
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the B2 defaults and stage/artifact plan without side effects.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=SEED,
        help="Seed used for displayed artifact paths (default: %(default)s).",
    )
    args = parser.parse_args(argv)

    if not args.dry_run:
        apply_environment()
    print(format_plan(args.seed))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
