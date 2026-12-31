# `source/` — self-contained Approach-B v2 runner

Self-contained runnable copy of the Approach-B v2 pipeline. It uses a copied
runtime under `source/lib/`, copied config inputs under `source/config/`, and
never imports from `src/`.

## Run

From the repository root, with no arguments:

```bash
python source/run_all_stages.py
```

Defaults live in `source/config_approach_b_v2.py` (Approach-B v2):

- `seed=42`, `device=auto`, `jobs=8`, late window enabled, 10 CV folds, 20% holdout
- HPO trials: GAT 50, RF 50, ResNet 25
- signal dir `data/processed_approach_b_v2`, results `results/approach_b_v2`,
  connectivity `results/connectivity`, logs `logs/`
- environment variables `PYTHONPATH` (`source/lib:source`),
  `ICARE_SIGNAL_DIR`, `ICARE_SIGNAL_SOURCE=approach_b_v2`,
  `ICARE_RESULTS_DIR`, `ICARE_CONNECTIVITY_DIR`

## Stages

Stages run sequentially and stop at the first failure:

1. `01_data.py` — check local raw data presence/integrity (no S3 download)
2. `02_preprocess.py` — preprocess early and late windows
3. `03_features.py` — build unified parquet and manifest
4. `04_connectivity.py` — precompute TE caches and cohort connectivity
5. `05_cv.py` — read and validate the canonical split plan only (read-only;
   no new `splits/` artifacts and no training)
6. `06_hpo.py` — tuned GAT, RF and ResNet studies
7. `07_train.py` — train the eight reported arms, then run
   `build_validation_predictions.py` as the final step
8. `08_evaluate.py` — evaluate the eight reported arms on holdout
9. `09_statistics.py` — statistical and downstream reports
10. `10_interpret.py` — interpretability, occlusion, attention, attribution
11. `11_diagnostics.py` — repeated CV, topology controls, ablations, TE audits

### Reported model arms and per-model files

Eight arms: default GAT, tuned GAT, EEG-only GAT, ECG-only GAT, untuned RF,
tuned RF, untuned ResNet, tuned ResNet.

- HPO (3 tuned arms): `hpo_tuned_gat.py`, `hpo_tuned_rf.py`,
  `hpo_tuned_resnet.py`
- Train (8 arms): `train_default_gat.py`, `train_tuned_gat.py`,
  `train_eeg_only_gat.py`, `train_ecg_only_gat.py`, `train_untuned_rf.py`,
  `train_tuned_rf.py`, `train_untuned_resnet.py`, `train_tuned_resnet.py`
- Evaluate (8 arms): `evaluate_default_gat.py`, `evaluate_tuned_gat.py`,
  `evaluate_eeg_only_gat.py`, `evaluate_ecg_only_gat.py`,
  `evaluate_untuned_rf.py`, `evaluate_tuned_rf.py`,
  `evaluate_untuned_resnet.py`, `evaluate_tuned_resnet.py`

Diagnostic children under `11_diagnostics.py`:
`repeated_cv_all_models.py`, `topology_controls_gat.py`,
`ablation_gat_single_modalities.py`.

## Options and artifacts

`run_all_stages.py` accepts `--from STAGE`, `--to STAGE`, `--only STAGE[,STAGE...]`
(not combined with `--from`/`--to`), plus the common options `--dry-run` (print
planned commands without executing), `--force`, `--seed`, and `--device`.

Individual stage and model files are independently runnable and share the
common options `--dry-run`, `--force`, `--seed`, and `--device`. Some files
also accept script-specific options (for example `--jobs` in
`train_eeg_only_gat.py`); `--from`/`--to`/`--only` belong to
`run_all_stages.py`.

Valid existing B2 artifacts are reused/skipped; `--force` reruns them.
Corrupt existing artifacts are refused with an error rather than overwritten.

### Validation predictions and evaluation

`07_train.py` ends by invoking `source/build_validation_predictions.py`,
which writes `val_default_gat_eeg_ecg_s42.npz` and
`val_rf_tuned_eeg_ecg_s42.npz` only after its validation checks pass. A
no-argument run uses the B2 defaults; valid existing outputs are reused unless
`--force` is given, corrupt or mismatched outputs are refused, and `--dry-run`
writes nothing.

These map to config artifact roles `val_default_gat_npz`,
`val_rf_tuned_npz`, `eval_default_gat`, and `eval_rf_tuned`. Once the
predictions exist, `evaluate_default_gat.py` and `evaluate_tuned_rf.py` produce
the two eval JSON reports (and sidecars per evaluator).

## Verification scope

Verification is read-only: `compileall`, `--help`, `--dry-run`, and checking
that `source/` does not import `src/`. No real pipeline rerun is implied.
