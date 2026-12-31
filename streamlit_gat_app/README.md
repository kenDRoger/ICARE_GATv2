# EEG–ECG Multimodal GAT Streamlit App

This app accepts one patient's raw WFDB recording folder. It preserves the folder structure, discovers matching `*EEG.hea` / `*ECG.hea` segments, validates each pair using the uploaded project's recording QC, selects the earliest eligible five-minute window from each acquisition-time range (early and late), preprocesses the windows, extracts notebook features, constructs the 20-node graph input, and runs the bundled proposed-model `gat_eeg_ecg_final_s42.pt` checkpoint.

## 1. Requirements

- Python 3.10 or newer
- Streamlit 1.52 or newer (required for browser folder upload)
- Plotly 5.18 or newer (interactive result visualizations; installed through `requirements.txt`)
- One patient's raw WFDB folder, containing:
  - one or more EEG headers named `*EEG.hea`;
  - the matching ECG headers named `*ECG.hea` in the same directory;
  - every `.mat` signal file referenced by those headers.

Upload the patient folder, not its files individually. The app preserves the selected folder's relative paths and subfolders, so the header can resolve its `.mat` signal filename. Multiple EEG/ECG segments are supported and checked in sorted filename order.

Example folder layout (one patient; repeat the four-file pattern for additional segments):

```text
patient_001/
├── segment01EEG.hea
├── segment01EEG.mat
├── segment01ECG.hea
├── segment01ECG.mat
├── segment02EEG.hea
├── segment02EEG.mat
├── segment02ECG.hea
└── segment02ECG.mat
```

Each EEG/ECG pair must be in the same directory and use matching filenames apart from `EEG` versus `ECG`. Upload one patient directory only; do not upload a parent folder that mixes several patients.

## 2. Install and run

Open a terminal in this folder and run:

```bash
python -m venv .venv
```

Activate the environment:

**Windows:**

```powershell
.venv\Scripts\activate
```

**macOS / Linux:**

```bash
source .venv/bin/activate
```

Install dependencies and launch Streamlit:

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

The app uses CPU inference by default unless CUDA is available.

**Startup optimization:** the upload page loads first. NumPy, WFDB, NeuroKit2, PyTorch, PyTorch Geometric, the feature-extraction module, and the GAT checkpoint are loaded lazily when you click the inference button. The first prediction is therefore slower than later predictions; Streamlit caches the imported pipeline and loaded model for the running session.

## 2.1 If the page is blank or still says “Streamlit”

Use the same Python interpreter to install the dependencies and launch the app:

```powershell
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

The app sets its page title before importing the scientific and model packages. If an import still fails, it displays the startup error in the page, including the Python executable and full traceback. Make sure the terminal's current directory is the folder containing this `app.py` and `requirements.txt`.

## 3. Processing flow implemented

1. Stage the uploaded patient folder while preserving relative paths and filenames referenced by WFDB headers.
2. Discover sibling `*EEG.hea` / `*ECG.hea` segment pairs in sorted filename order, then read them with `wfdb.rdrecord`.
3. For each segment reached before an eligible window is found, apply the exact `recording_qc.validate_pair()` checks: same valid sample rate, valid WFDB signal shapes, same sample length, exactly one of each required EEG channel, an ECG/EKG first ECG channel, and matching header comments.
4. For each valid pair in order, scan non-overlapping 5-minute windows and select the earliest window whose native EEG missing-data fraction is at most 30% (`recording_qc.eligible`). If one segment has no eligible window, continue to the next pair. Within each acquisition-time cluster this reproduces the training pipeline's `find_clean_window` selection.
5. Apply the preprocessing sequence from `src/run_pipeline.py` and `src/data/preprocess.py`:
   - missing-data handling and mask generation;
   - polyphase resampling to 256 Hz;
   - fourth-order Butterworth filtering (EEG 0.5–40 Hz; ECG 0.5–100 Hz);
   - per-channel robust EEG normalization using median and IQR;
   - no ICA component rejection, matching the uploaded `run_pipeline.py` path;
   - signals stay float64 through preprocessing and feature extraction, matching the training npz features, and are cast to float32 only at the model boundary.

The missing-data helper treats NaN, infinity, near-zero samples, and sliding 0.5-second near-flatline windows as missing. Gaps shorter than 19.5 ms are linearly interpolated; longer gaps are set to zero and remain masked as missing. The source's per-recording QC status is reported but is not used as an extra window-selection gate. The EEG observability bits of the GAT node input use the flatline-aware missing mask from the same preprocessing path, matching the Approach-B v2 stored npz masks.
6. Apply the feature extraction logic from `02_feature_extraction.ipynb` cell 3:
   - 10-second EEG epochs;
   - one Pan–Tompkins R-peak detection over the complete ECG recording;
   - RR interval limits of 0.30–2.00 seconds;
   - EEG Welch band power for delta (0.5–4 Hz), theta (4–8 Hz), alpha (8–13 Hz), and beta (13–30 Hz);
   - SDNN, RMSSD, LF, and HF using a trailing 120-second RR history and 4 Hz interpolation.
7. Build the GAT node tensor using the feature construction in `src/features/node_features.py` and `src/features/parquet_loader.py`:
   - 19 EEG nodes + 1 ECG node;
   - 4 relative EEG band-power / log-transformed HRV values;
   - 4 observability values;
   - final shape `(number_of_10s_clips, 20, 8)`;
   - missing HRV values use the patient median first, then the bundled development-pool medians in `assets/hrv_reference_medians.json` (same CV-pool fallback as training) while keeping their validity bits at 0.
8. Build a directed, weighted top-5 TE graph from the cohort-mean TE matrix (or an uploaded matrix), then reconstruct and load the bundled checkpoint's architecture from its tensor shapes. The bundled checkpoint is the proposed-model HPO/refit artifact (`results/approach_b_v2/models/gat_eeg_ecg_final_s42.pt`) and resolves to:
   - 8 input features per node;
   - 3 GATv2 layers;
   - 8 attention heads per layer;
   - 64 output features per head;
   - weighted graph messages enabled;
   - edge-feature branch disabled;
   - no patient-level MIL branch.

   This is **not** the separate fixed default architecture (2 layers, 16 heads, hidden=128) described by `train_default_gat.py`. The app reads the attention-head, hidden, and layer dimensions from the saved tensors and verifies the linear-layer shapes before constructing the model. Dropout is not stored in a state_dict; it is set to 0.0 for inference, where dropout is disabled by `model.eval()` in any case.
9. Predict each 10-second clip and average the clip sigmoid outputs to obtain the patient-level score, matching the mean-per-patient aggregation in the uploaded project code.

## 4. Important graph limitation

The HPO/refit path in `src/run_experiments.py` uses a cohort-averaged development-pool TE graph for the final refit. By default the app reads that cache through `results/connectivity/cohort_te.json` (the 20×20 aggregate `.npz` it names), applying the project's directed, weighted top-5 adjacency with max-normalised weights.

Options:

- Default: use the `cohort_te.json` cohort-mean TE cache when it is present.
- Override: upload a 20×20 cohort-averaged TE matrix as `.npy` or `.npz` (the `.npz` should contain an array named `te` or `te_mean`).
- Experimental proxy: when neither is available, the app calculates a mask-aware 20×20 TE matrix from the new recording and labels it as a **per-recording TE proxy**, warning that it is not the exact training graph protocol.

The checkpoint itself does not identify the graph mode or contain the graph matrix or HPO report.

## 5. HRV imputation

The training feature loader imputes missing HRV values using the patient's median, then a development-pool median if that patient has no valid value for a metric. This app does the same: it uses the uploaded patient's median first, then the bundled static development-pool medians in `assets/hrv_reference_medians.json` (computed from the seed-42 CV pool's training feature table with provenance recorded in the asset) while keeping the observability bit at 0 for imputed values. The UI reports when this fallback is used.

## 6. Outputs

The redesigned app includes an overview dashboard with a score gauge and clip timeline, EEG band-power trends and channel-by-epoch heatmaps, HRV trends, TE and GAT-attention heatmaps, a directed connectivity map, QC/feature diagnostics, and a dedicated downloads area. The complete feature table remains available in a collapsible section. These are presentation changes only; they do not change the values supplied to the model.

It also provides downloads for the extracted feature table, GAT node features, graph/attention arrays, and prediction summary.

With the bundled checkpoint, matching window selection, float64 preprocessing, development-pool HRV fallback medians, and the cohort TE cache, the raw-folder flow reproduces the stored holdout probabilities for full two-window holdout folders (for example 0732 and 0303). A folder with only one acquisition-time range remains a PARTIAL single-window run and cannot match a two-window holdout prediction.

## 7. Research-use warning

This is an inference utility for research and pipeline inspection, not a medical device. Its output is not a clinical diagnosis or treatment recommendation. Predictions can still differ from an exact reproduction of the trained evaluation pipeline for partial single-window folders, when the cohort TE cache is unavailable and the per-recording TE proxy is used, or when the uploaded recording differs from the training snapshot window.


## Inference-only behavior

This application does **not** train, fine-tune, or refit the GAT. It reconstructs the architecture compatible with `gat_eeg_ecg_final_s42.pt`, loads the saved `state_dict`, switches the model to evaluation mode, and predicts under `torch.inference_mode()`. No optimizer, loss function, backward pass, epoch loop, or training-data loader is used by the Streamlit inference path.

The inference sequence is: raw patient folder upload -> pair discovery and source QC -> earliest eligible window per acquisition-time range -> project preprocessing (float64) -> notebook feature extraction -> 20 nodes with 8 values per node -> cohort-mean TE graph (or uploaded / per-recording proxy) -> directed top-5 max-normalised weighted graph with self-loops -> saved proposed-model GAT checkpoint -> clip and patient-level outputs.

**Graph compatibility note:** In `src/run_experiments.py`, the final refit graph is obtained from `graphs['holdout']`. In `src/graph/fold_graphs.py`, that graph uses the mean of per-patient TE matrices over `plan.cv_pool_patients`, and the app reads its canonical cache via `results/connectivity/cohort_te.json`. If that cache is unavailable, the app supports uploading the exact matrix; otherwise it falls back to a per-recording TE graph, which follows the same estimator and graph builder but is not identical to the final-refit cohort-mean graph.

## 8. Interface redesign

The application uses a sidebar for patient-folder upload and optional TE matrix selection, with separate result tabs for Overview, Signals & Features, Graph Explorer, QC & Diagnostics, and Downloads. Plotly is used for interactive charts and heatmaps. The overview dashboard, feature extracts, graph construction, and model inference share the same parity path: raw-folder upload, eligible-window selection, float64 preprocessing, notebook features, cohort-mean TE graph, bundled proposed-model checkpoint, and mean-of-clip scoring.
