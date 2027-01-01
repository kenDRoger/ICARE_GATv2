# ICARE Thesis — CPC outcome modelling (Approach-B v2)

End-to-end pipeline that classifies the CPC outcome (0 = Good, 1 = Poor) of post-anoxic coma
patients from EEG/ECG, comparing a **multimodal Graph Attention Network (GATv2)** against a
**1-D ResNet** (raw signals) and a **Random Forest** (tabular features), with patient-level
stratified cross-validation, hyperparameter tuning, holdout evaluation, statistical testing,
attention interpretability and an official PhysioNet Challenge 2023 score.

The canonical code lives in `source/`; every committed result lives under
`results/approach_b_v2/` (plus a few kept root-level exceptions, listed below).

## Repository layout

```
source/                    canonical Approach-B v2 pipeline
  run_all_stages.py        stage runner (01_data ... 11_diagnostics)
  01_data.py ... 11_diagnostics.py
  train_*.py               per-model training entry points (GAT, RF, ResNet, modality arms)
  evaluate_*.py            per-model holdout evaluation
  hpo_tuned_*.py           per-model tuning studies
  lib/                     shared runtime (paths, cv, train, evaluate, stats, interpret, graph/)
  lib/scripts/             report and figure helpers used by the stages
  config/                  grid_space.json, resnet_tuned_grid.json
config/                    root grid_space.json (shared with the kept src dependency subset)
requirements.txt           environment dependencies
pyproject.toml             packaging metadata (optional `uv sync` install)
scripts/                   three standalone investigations (see below)
src/                       minimal import-only dependency subset used by scripts/
data/raw/                  raw WFDB recordings
data/processed/            metadata.csv, processed_data_v2.parquet
data/processed_approach_b_v2/  B2 signal layout consumed by the pipeline
results/approach_b_v2/     canonical reports, predictions, hpo, plots, models
results/connectivity/      transfer-entropy caches and cohort descriptor
results/physionet/         Challenge 2023 submission exports and scores
results/plots/             committed figure copies
results/reports/           kept root split plan and diagnosis inputs/outputs
streamlit_gat_app/         demo web app
tools/evaluation-2023/     official PhysioNet Challenge 2023 scorer
```

## Environment

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## Downloading the raw data

`streamlit_gat_app/src/data/download.py` downloads the I-CARE recordings used in this study from the
controlled-access Amazon S3 copy hosted by the Brain Data Science Platform (BDSP). You need your
own approved BDSP access; no credentials are stored in this repository.

1. Save your AWS keys under a profile named `physionet`: `aws configure --profile physionet`
   (region `us-east-1`).
2. Set the environment variable `BDSP_S3_ACCESS_POINT_ALIAS` to your BDSP access point alias.
3. Run `python streamlit_gat_app/src/data/download.py` (`--mode early` or `--mode late` fetches one window only).

The 273 patients are listed in `data/raw/valid_patients.txt`, and the 24-48 h segments in
`data/raw/late_window_candidates_s3.csv`. Files go to `data/raw/training/` and
`data/raw/training_late/`, and labels to `data/processed/metadata.csv`. Files that already exist
are skipped. Check the result with `python source/01_data.py`.

`python source/02_preprocess.py` reuses the processed signals already in this repository. To
preprocess the downloaded recordings again, write to a new folder:
`python source/lib/run_pipeline.py --mode both --output-dir data/processed_rerun`.

## Running the canonical pipeline

```bash
python source/run_all_stages.py             # stages 01_data ... 11_diagnostics, fail-fast
python source/run_all_stages.py --dry-run   # print the planned commands only
```

| Option | Meaning |
|---|---|
| `--from STAGE` | first stage to run (default `01_data`) |
| `--to STAGE` | last stage to run (default `11_diagnostics`) |
| `--only STAGE[,STAGE...]` | run only these stages; cannot be combined with `--from`/`--to` |
| `--dry-run` | print the planned commands without executing |
| `--force` | ignore valid existing artifacts and rerun |
| `--seed SEED` | random seed (default `42`) |
| `--device DEVICE` | `auto`, `cpu` or `cuda` (default `auto`) |

The runner exports `ICARE_RESULTS_DIR=results/approach_b_v2` and
`ICARE_SIGNAL_DIR=data/processed_approach_b_v2` (plus connectivity and signal-source
variables), so all stages read and write the canonical namespaces. The authoritative split
plan `results/reports/cv_plan_42.json` is read (and validated) by stage `05_cv`.

Stage overview: `01_data` checks raw data presence; `02_preprocess` builds the B2 signal
layout; `03_features` builds the unified parquet; `04_connectivity` precomputes TE caches and
cohort artifacts; `05_cv` validates the canonical split plan; `06_hpo` runs the tuned GAT, RF
and ResNet studies; `07_train` trains the eight reported arms; `08_evaluate` scores them on
the holdout; `09_statistics` runs the statistical and report scripts; `10_interpret` runs
calibration, interpretability, occlusion and attention; `11_diagnostics` runs repeated CV,
topology controls, single-modality ablations, TE evidence, audits and figures.

## Artifact and traceability map

Committed values are readable directly from `results/`; the third column is the regeneration
entry point (a `source/` stage, or the `source/lib/` / `source/lib/scripts/` helper that stage
invokes). Retraining stages are `06_hpo` and `07_train`; `04`–`05` and `08`–`11` recompute
reports and figures from committed artifacts.

| Thesis item | Committed artifact(s) | Regeneration entry point |
|---|---|---|
| Table 4.2 — cohort and split counts (269 scored; 215 pool / 54 holdout; 10 folds; 60 clips/patient) | `results/reports/cv_plan_42.json`; `data/processed/metadata.csv`; `results/approach_b_v2/reports/default_gat_eeg_ecg_s42.json` | `source/05_cv.py`; `source/08_evaluate.py` |
| Preprocessing / feature / graph constants (20 nodes, TE q=3 stride=4, top-k=5 directed + self-loops) | `results/connectivity/cohort_te.json`; `results/approach_b_v2/reports/flat_window_bandpower_audit_s42.json` | `source/04_connectivity.py`; `source/11_diagnostics.py`; `scripts/build_cohort_te_descriptor.py` |
| Table 4.3 — eight holdout arms and CIs; Table 4.5 — confusion counts | `results/approach_b_v2/reports/holdout_*_s42.json`, `eval_*_s42.json`, `confusion_counts_s42.json`, `holdout_auc_ci_s42.json`; `results/approach_b_v2/predictions/holdout_*.npz` | `source/07_train.py`; `source/08_evaluate.py`; `source/09_statistics.py` |
| Table 4.4 — repeated CV (multimodal, default GAT, tuned RF, tuned ResNet, EEG-only, ECG-only) | `results/approach_b_v2/reports/repeated_cv_s42.json`, `repeated_cv_default_s42.json`, `repeated_cv_rf_s42.json`, `repeated_cv_rf_tuned_s42.json`, `repeated_cv_resnet_s42.json`, `repeated_cv_resnet_tuned_s42.json`, `repeated_cv_eeg_s42.json`, `repeated_cv_ecg_s42.json` | `source/11_diagnostics.py`; `source/09_statistics.py`; `source/lib/scripts/run_repeated_cv_rf_tuned.py` |
| Table 4.6 — paired DeLong / Holm family and H1 verdict; supplementary McNemar | `results/approach_b_v2/reports/holdout_diff_ci_s42.json`, `stats_gat_eeg_ecg_s42.json`, `holdout_diff_ci_tuned_rf_s42.json`, `mcnemar_s42.json`, `tuning_default_s42.json` | `source/09_statistics.py` |
| Table 4.7 — selected threshold, clinical criteria, Clopper-Pearson, calibration, probability separation | `results/approach_b_v2/reports/eval_gat_eeg_ecg_s42.json`, `clopper_pearson_s42.json`, `calibration_gat_eeg_ecg_s42.json`, `prob_overlap_s42.json` | `source/08_evaluate.py`; `source/09_statistics.py`; `source/10_interpret.py` |
| Table 4.8 — search space and tuned hyperparameters | `config/grid_space.json`; `source/config/resnet_tuned_grid.json`; `results/approach_b_v2/hpo/hpo_summary_late.json`, `study_cv_s42_30b2411e_late.db`, `rf_tuned_s42.json`, `resnet_tuned_s42.json` | `source/06_hpo.py` |
| Table 4.9 — per-fold AUC and best epochs; Table 4.10 — default vs tuned comparisons | `results/approach_b_v2/reports/cv_gat_eeg_ecg_s42.json`, `default_gat_eeg_ecg_s42.json`, `holdout_resnet_tuned_eeg_ecg_s42.json`, `val_resnet_tuned_eeg_ecg_s42.json`, `gat_default_fold*_history_s42.json`, `tuning_default_s42.json` | `source/06_hpo.py`; `source/07_train.py`; `source/09_statistics.py` |
| Table 4.11 — hub-attention summaries; Figure 4.9 — attention panels | `results/approach_b_v2/reports/interpret_gat_eeg_ecg_s42.json`, `attention_arms_s42.json`, `edge_attention_means_s42.json`; `results/approach_b_v2/plots/attention_{0632,0678,0754,0829}_s42.png` | `source/10_interpret.py`; `source/lib/scripts/plot_attention_patients.py` |
| Table 4.12 — per-patient probabilities and largest-ΔP edges | `results/approach_b_v2/reports/patient_threshold_status_s42.json`, `error_case_profile_s42.json`, `occlusion_gat_eeg_ecg_s42.json`, `occlusion_edges_gat_eeg_ecg_s42.csv`, `reclassification_s42.json`, `fidelity_effect_size_s42.json`, `attribution_eeg_only_s42.json` | `source/09_statistics.py`; `source/10_interpret.py` |
| Table 4.13 — topology controls (per-patient TE, random, fully connected vs fold-mean TE) | `results/approach_b_v2/reports/per_patient_graph_s42.json`; `results/approach_b_v2/reports/cv_gat_eeg_ecg_s42.json` | `source/11_diagnostics.py` (`topology_controls_gat.py`) |
| Figures 4.1–4.5 — landing and demo patient panels (0732 / 0303 / 0829 / 0286) | `results/plots/demo_{landing,tp_0732,tn_0303,fn_0829,fp_0286}_s42.png`; `results/approach_b_v2/predictions/holdout_gat_eeg_ecg_s42.npz`; `results/approach_b_v2/reports/patient_threshold_status_s42.json` | `source/09_statistics.py`; UI captures from `streamlit_gat_app/app.py` |
| Figure 4.6 — reliability diagram | `results/approach_b_v2/reports/calibration_gat_eeg_ecg_s42.json`; `results/approach_b_v2/plots/calibration_gat_eeg_ecg_s42.png` | `source/10_interpret.py`; `source/lib/scripts/plot_calibration.py` |
| Figures 4.7–4.8 — training diagnostics and ten-fold learning curves | `results/approach_b_v2/reports/training_diagnostics_s42.json`, `validation_loss_folds_s42.json`; `results/approach_b_v2/plots/{loss_curves,val_auc_curves,validation_loss_folds,learning_curves_folds}_s42.png` | `source/09_statistics.py`; `source/lib/scripts/log_validation_loss_folds.py`, `plot_validation_loss_folds.py`, `plot_learning_curves_folds.py` |
| Figures 4.10–4.11 — top occlusion edges and attention comparison | `results/approach_b_v2/plots/occlusion_top_edges_s42.png`, `occlusion_vs_attention_s42.png`; `results/approach_b_v2/reports/occlusion_vs_attention_correlations_s42.json` | `source/lib/scripts/plot_occlusion_top_edges.py`, `plot_occlusion_vs_attention.py` (stage `11_diagnostics`) |
| Figures 4.12–4.13 — TE sparsity/distribution, surrogates and audits | `results/approach_b_v2/reports/te_surrogates_s42.json`, `te_surrogates_shuffled_s42.json`, `te_distribution_s42.json`, `te_masked_segments_s42.json`, `te_kl_sensitivity_s42.json`, `te_epoch_length_s42.json`, `flat_window_bandpower_audit_s42.json`; `results/approach_b_v2/plots/{te_sparsity,te_distribution_s42}.png`; `results/reports/flat_window_raw_fetch_manifest.csv` (read-only manifest) | `source/11_diagnostics.py` (circular-shift mode); `source/lib/te_surrogates.py --surrogate-mode time_shuffled` |
| Appendix — 54-patient error-case table | `results/approach_b_v2/reports/patient_threshold_status_s42.json`, `error_case_profile_s42.json` | `source/09_statistics.py` |
| Challenge score (e.7.2) | `results/approach_b_v2/reports/challenge_score_check_s42.json`; `results/physionet/scores.csv` | `source/lib/physionet.py`; `source/09_statistics.py`; `tools/evaluation-2023/evaluate_model.py` |

### Time-shuffled TE surrogates

Regenerate `results/approach_b_v2/reports/te_surrogates_shuffled_s42.json` with the
Approach-B v2 environment exported:

```bash
export ICARE_SIGNAL_DIR="$PWD/data/processed_approach_b_v2"
export ICARE_SIGNAL_SOURCE=approach_b_v2
export ICARE_RESULTS_DIR=results/approach_b_v2
export ICARE_CONNECTIVITY_DIR="$PWD/results/connectivity"
python source/lib/te_surrogates.py --patients 50 --surrogates 5 --seed 42 --surrogate-mode time_shuffled
```

Kept root-level exceptions (outside `results/approach_b_v2/`):
`results/reports/cv_plan_42.json` (canonical split plan), `results/reports/histories/`,
`results/reports/cv_gat_eeg_s42.json`, `results/reports/holdout_gat_eeg_s42.json` and
`results/predictions/holdout_gat_eeg_s42.npz` (EEG-only history inputs),
`results/reports/flat_window_raw_fetch_manifest.csv` (raw-fetch manifest),
`results/reports/eeg_only_collapse_diagnosis_s42.json` (diagnosis output).

## Standalone root scripts

| Script | Purpose and output |
|---|---|
| `scripts/investigate_ecg_gap.py` | probes the ECG performance gap; writes `results/approach_b_v2/reports/ecg_gap_investigation_s42.json` |
| `scripts/diagnose_eeg_only_collapse.py` | explains the EEG-only collapse against the kept root history artifacts; writes `results/reports/eeg_only_collapse_diagnosis_s42.json` |
| `scripts/build_cohort_te_descriptor.py` | writes the cohort TE descriptor `results/connectivity/cohort_te.json` |

The ECG-gap probe reads and writes the Approach-B v2 namespaces, so export the environment
from the pipeline section first:

```bash
export ICARE_SIGNAL_DIR="$PWD/data/processed_approach_b_v2"
export ICARE_SIGNAL_SOURCE=approach_b_v2
export ICARE_RESULTS_DIR=results/approach_b_v2
export ICARE_CONNECTIVITY_DIR="$PWD/results/connectivity"
python scripts/investigate_ecg_gap.py
```

The other two use the default root paths:

```bash
python scripts/diagnose_eeg_only_collapse.py
python scripts/build_cohort_te_descriptor.py
```

They import a minimal dependency subset from `src/`, which is the only remaining use of that
tree — there are no `src/` commands to run.

## Demo app and official scorer

- `streamlit_gat_app/` — interactive demo of the trained multimodal GAT; from that directory
  run `python -m streamlit run app.py`.
- `tools/evaluation-2023/evaluate_model.py` — the official PhysioNet Challenge 2023 scorer.
  With exports in place:

```bash
python tools/evaluation-2023/evaluate_model.py \
    results/physionet/labels results/physionet/outputs results/physionet/scores.csv
```
