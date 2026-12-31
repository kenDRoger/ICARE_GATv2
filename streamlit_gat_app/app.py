from __future__ import annotations

from pathlib import Path
import json
import re
import sys
import tempfile
import traceback

import streamlit as st

st.set_page_config(
    page_title="EEG–ECG GAT",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
      :root {
        --ng-ink: #17233b;
        --ng-muted: #6c7890;
        --ng-blue: #3977e8;
        --ng-cyan: #38b7c8;
        --ng-green: #159b77;
        --ng-line: rgba(113, 133, 166, .18);
        --ng-surface: rgba(255,255,255,.88);
      }
      html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }
      .stApp {
        background:
          radial-gradient(circle at 8% 0%, rgba(57,119,232,.09), transparent 27rem),
          radial-gradient(circle at 95% 8%, rgba(56,183,200,.08), transparent 25rem),
          linear-gradient(180deg, #f5f8fd 0%, #f7f9fc 48%, #f3f6fb 100%);
        color: var(--ng-ink);
      }
      [data-testid="stHeader"] { background: rgba(245,248,253,.72); }
      [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #101d34 0%, #162946 100%);
        border-right: 1px solid rgba(255,255,255,.07);
      }
      [data-testid="stSidebar"] * { color: #edf4ff; }
      [data-testid="stSidebar"] [data-testid="stWidgetLabel"] p,
      [data-testid="stSidebar"] .stCaption { color: #b8c7dc !important; }
      [data-testid="stSidebar"] input,
      [data-testid="stSidebar"] [data-baseweb="select"] > div {
        background: rgba(255,255,255,.09) !important;
        border-color: rgba(255,255,255,.17) !important;
      }
      [data-testid="stSidebar"] [data-testid="stFileUploader"] section {
        background: rgba(255,255,255,.07);
        border: 1px dashed rgba(202,220,247,.35);
        border-radius: 14px;
      }
      [data-testid="stSidebar"] [data-testid="stFileUploader"] button {
        color: #17233b !important;
      }
      .block-container { padding-top: 2.0rem; padding-bottom: 3rem; max-width: 1500px; }
      h1, h2, h3 { font-family: 'Manrope', sans-serif !important; letter-spacing: -.035em; color: var(--ng-ink); }
      h1 { font-weight: 800 !important; }
      h2, h3 { font-weight: 750 !important; }
      p, li, label { color: #43516a; }
      [data-testid="stMetric"] {
        background: rgba(255,255,255,.83);
        border: 1px solid var(--ng-line);
        padding: 15px 17px;
        border-radius: 16px;
        box-shadow: 0 5px 18px rgba(31,55,91,.035);
      }
      [data-testid="stMetricLabel"] p { color: #6c7890 !important; font-size: .78rem; font-weight: 650; }
      [data-testid="stMetricValue"] { color: #17233b !important; font-family: 'Manrope', sans-serif; }
      [data-testid="stVerticalBlockBorderWrapper"] {
        border-color: var(--ng-line) !important;
        border-radius: 18px !important;
        background: rgba(255,255,255,.76);
        box-shadow: 0 7px 24px rgba(31,55,91,.035);
      }
      [data-testid="stTabs"] [data-baseweb="tab-list"] {
        gap: 7px; background: rgba(226,233,244,.68); padding: 6px;
        border-radius: 14px; border: 1px solid rgba(113,133,166,.13);
      }
      [data-testid="stTabs"] button[role="tab"] {
        border-radius: 10px; padding: 9px 15px; color: #596780; font-weight: 650;
      }
      [data-testid="stTabs"] button[aria-selected="true"] {
        background: white; color: #245fca; box-shadow: 0 2px 8px rgba(31,55,91,.08);
      }
      .ng-hero {
        padding: 26px 30px; border-radius: 24px; margin-bottom: 18px;
        background: linear-gradient(116deg, #142642 0%, #1b3a61 58%, #23617a 100%);
        color: #fff; box-shadow: 0 15px 35px rgba(23,48,83,.16);
        position: relative; overflow: hidden;
      }
      .ng-hero:after { content: ''; position:absolute; width:280px; height:280px; right:-60px; top:-130px;
        border:1px solid rgba(255,255,255,.14); border-radius:50%; box-shadow:0 0 0 28px rgba(255,255,255,.035),0 0 0 58px rgba(255,255,255,.025); }
      .ng-eyebrow { color:#9ec8ff; font-size:.72rem; font-weight:800; letter-spacing:.16em; text-transform:uppercase; margin-bottom:8px; }
      .ng-hero-title { color:#fff; font:800 2rem 'Manrope',sans-serif; letter-spacing:-.045em; margin:0; }
      .ng-hero-copy { color:#d0def0; max-width:850px; margin-top:9px; font-size:.96rem; line-height:1.65; }
      .ng-chip { display:inline-block; border-radius:999px; padding:6px 11px; font-size:.72rem; font-weight:750; letter-spacing:.02em; }
      .ng-chip-blue { color:#d9e9ff; background:rgba(98,158,255,.18); border:1px solid rgba(172,205,255,.22); }
      .ng-chip-green { color:#baf4df; background:rgba(39,184,137,.16); border:1px solid rgba(125,237,199,.24); }
      .ng-step { border:1px solid rgba(113,133,166,.16); background:rgba(255,255,255,.8); border-radius:16px; padding:15px 15px 14px; min-height:105px; }
      .ng-step-num { color:#3977e8; font:800 .72rem 'Manrope',sans-serif; letter-spacing:.11em; }
      .ng-step-title { color:#1a2942; font:750 .94rem 'Manrope',sans-serif; margin-top:7px; }
      .ng-step-sub { color:#738098; font-size:.76rem; margin-top:3px; line-height:1.4; }
      .ng-section-kicker { color:#75839a; font-size:.7rem; font-weight:800; letter-spacing:.13em; text-transform:uppercase; margin-bottom:5px; }
      .ng-soft-note { border-left:3px solid #4e8bea; padding:9px 13px; background:rgba(57,119,232,.06); border-radius:0 10px 10px 0; color:#52617a; font-size:.84rem; }
      .ng-sidebar-brand { padding: 8px 4px 22px; }
      .ng-sidebar-brand-title { color:#fff; font:800 1.22rem 'Manrope',sans-serif; letter-spacing:-.035em; }
      .ng-sidebar-brand-sub { color:#9db0ca; font-size:.72rem; margin-top:3px; }
      .ng-sidebar-label { color:#91add0; font-size:.68rem; font-weight:800; letter-spacing:.15em; text-transform:uppercase; margin:15px 0 8px; }
      .ng-footnote { color:#8390a5; font-size:.76rem; }
      div.stButton > button[kind="primary"] { border-radius:12px; min-height:48px; font-weight:750; box-shadow:0 7px 16px rgba(57,119,232,.2); }
      div.stDownloadButton > button { border-radius:11px; font-weight:650; }
      [data-testid="stExpander"] { border:1px solid var(--ng-line); border-radius:14px; background:rgba(255,255,255,.65); }
      .stAlert { border-radius:13px; }
      @media (max-width: 800px) { .ng-hero {padding:22px;} .ng-hero-title{font-size:1.55rem;} }
    </style>
    """,
    unsafe_allow_html=True,
)

APP_DIR = Path(__file__).resolve().parent
SRC_DIR = APP_DIR / "src"
MODEL_PATH = APP_DIR / "gat_eeg_ecg_final_s42.pt"

@st.cache_resource(show_spinner=False)
def get_pipeline_components():
    if str(SRC_DIR) not in sys.path:
        sys.path.insert(0, str(SRC_DIR))

    import numpy as np
    import pandas as pd

    from inference_pipeline import (
        ALL_CHANNELS,
        RecordingSelectionError,
        build_graph,
        build_model_node_features,
        compute_recording_te_matrix,
        discover_wfdb_pairs,
        derive_patient_id,
        select_inference_windows,
        load_cohort_te_matrix,
        load_gat_model,
        load_te_matrix_upload,
        preprocess_selected_windows,
        read_wfdb_pair_paths,
        run_gat_inference,
        stage_uploaded_wfdb_folder,
    )
    from notebook_features import extract_notebook_features
    from types import SimpleNamespace

    return SimpleNamespace(
        np=np,
        pd=pd,
        ALL_CHANNELS=ALL_CHANNELS,
        RecordingSelectionError=RecordingSelectionError,
        build_graph=build_graph,
        build_model_node_features=build_model_node_features,
        compute_recording_te_matrix=compute_recording_te_matrix,
        discover_wfdb_pairs=discover_wfdb_pairs,
        derive_patient_id=derive_patient_id,
        select_inference_windows=select_inference_windows,
        load_cohort_te_matrix=load_cohort_te_matrix,
        load_gat_model=load_gat_model,
        load_te_matrix_upload=load_te_matrix_upload,
        preprocess_selected_windows=preprocess_selected_windows,
        read_wfdb_pair_paths=read_wfdb_pair_paths,
        run_gat_inference=run_gat_inference,
        stage_uploaded_wfdb_folder=stage_uploaded_wfdb_folder,
        extract_notebook_features=extract_notebook_features,
    )


@st.cache_resource(show_spinner="Loading the trained GAT checkpoint...")
def get_model():
    components = get_pipeline_components()
    torch = __import__("torch")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    return components.load_gat_model(MODEL_PATH, device=device), device


ALL_CHANNELS = [
    "Fp1", "Fp2", "F3", "F4", "C3", "C4", "P3", "P4", "O1", "O2",
    "F7", "F8", "T3", "T4", "T5", "T6", "Fz", "Cz", "Pz", "ECG",
]


def safe_filename(value: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "_", value.strip())
    return cleaned.strip("._") or "recording"


def make_graph_archive(te_matrix, edge_index, edge_weight, attention):
    import io
    import numpy as np

    buffer = io.BytesIO()
    np.savez_compressed(
        buffer,
        te_matrix=np.asarray(te_matrix, dtype=np.float32),
        edge_index=np.asarray(edge_index, dtype=np.int64),
        edge_weight=np.asarray(edge_weight, dtype=np.float32),
        mean_attention=np.asarray(attention, dtype=np.float32),
        channel_names=np.asarray(ALL_CHANNELS),
    )
    return buffer.getvalue()


def make_node_archive(node_features):
    import io
    import numpy as np

    buffer = io.BytesIO()
    np.savez_compressed(
        buffer,
        node_features=np.asarray(node_features, dtype=np.float32),
        node_names=np.asarray(ALL_CHANNELS),
        feature_order=np.asarray(
            [
                "Delta_or_log_SDNN",
                "Theta_or_log_RMSSD",
                "Alpha_or_log_LF",
                "Beta_or_log_HF",
                "observed_Delta_or_SDNN",
                "observed_Theta_or_RMSSD",
                "observed_Alpha_or_LF",
                "observed_Beta_or_HF",
            ]
        ),
    )
    return buffer.getvalue()


def _plotly_layout(fig, height=390, margin=None):
    fig.update_layout(
        template="plotly_white",
        height=height,
        margin=margin or dict(l=24, r=24, t=42, b=24),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="DM Sans, sans-serif", color="#4e5d75", size=11),
        title_font=dict(family="Manrope, sans-serif", size=15, color="#1c2c46"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        hoverlabel=dict(bgcolor="#142642", font_color="white", bordercolor="#142642"),
    )
    fig.update_xaxes(showgrid=False, linecolor="rgba(113,133,166,.2)", zeroline=False)
    fig.update_yaxes(gridcolor="rgba(113,133,166,.13)", zeroline=False)
    return fig


def _heatmap_figure(matrix, title, colorbar_title, height=620):
    import plotly.graph_objects as go

    fig = go.Figure(
        data=go.Heatmap(
            z=matrix,
            x=ALL_CHANNELS,
            y=ALL_CHANNELS,
            colorscale="Tealgrn",
            colorbar=dict(title=colorbar_title, thickness=12, outlinewidth=0),
            hovertemplate="Source: %{y}<br>Target: %{x}<br>Value: %{z:.5f}<extra></extra>",
        )
    )
    fig.update_layout(title=title)
    fig.update_xaxes(side="bottom", tickangle=90, tickfont=dict(size=8, color="#1a2942"))
    fig.update_yaxes(autorange="reversed", tickfont=dict(size=9, color="#1a2942"), scaleanchor="x", scaleratio=1)
    return _plotly_layout(fig, height=height, margin=dict(l=45, r=15, t=55, b=110))


def _build_feature_trend(feature_df):
    import plotly.graph_objects as go

    bands = ["Delta", "Theta", "Alpha", "Beta"]
    colors = {"Delta": "#3b82f6", "Theta": "#14a3a8", "Alpha": "#8b6bd6", "Beta": "#e59b3c"}
    fig = go.Figure()
    for band in bands:
        cols = [c for c in feature_df.columns if c.endswith(f"_{band}")]
        if cols:
            values = feature_df[cols].mean(axis=1, skipna=True)
            fig.add_trace(
                go.Scatter(
                    x=feature_df["Start_Time"], y=values, mode="lines+markers",
                    name=f"{band} power", line=dict(width=2.5, color=colors[band]),
                    marker=dict(size=5),
                    hovertemplate=f"{band}<br>Start: %{{x}} s<br>Mean power: %{{y:.4g}}<extra></extra>",
                )
            )
    fig.update_layout(title="Mean EEG band power across 10-second epochs", xaxis_title="Epoch start (seconds)", yaxis_title="Mean absolute power")
    return _plotly_layout(fig, height=360)


def _build_hrv_trend(feature_df):
    import plotly.graph_objects as go

    fig = go.Figure()
    palette = {"SDNN": "#3b82f6", "RMSSD": "#13a89e", "LF": "#9a75d5", "HF": "#e59b3c"}
    for metric in ["SDNN", "RMSSD", "LF", "HF"]:
        if metric in feature_df:
            fig.add_trace(
                go.Scatter(
                    x=feature_df["Start_Time"], y=feature_df[metric], mode="lines+markers",
                    name=metric, connectgaps=False, line=dict(width=2.2, color=palette[metric]),
                    marker=dict(size=5),
                    hovertemplate=f"{metric}<br>Epoch start: %{{x}} s<br>Value: %{{y:.4g}}<extra></extra>",
                )
            )
    fig.update_layout(title="HRV features by epoch (120-second trailing history)", xaxis_title="Epoch start (seconds)", yaxis_title="Feature value")
    return _plotly_layout(fig, height=360)


def _build_network_figure(edge_index, edge_weight, max_edges=55):
    import numpy as np
    import plotly.graph_objects as go

    edge_index = np.asarray(edge_index)
    edge_weight = np.asarray(edge_weight)
    n_nodes = len(ALL_CHANNELS)
    angles = np.linspace(np.pi / 2, np.pi / 2 + 2 * np.pi, n_nodes, endpoint=False)
    xs = np.cos(angles)
    ys = np.sin(angles)

    non_self = np.where(edge_index[0] != edge_index[1])[0]
    if len(non_self):
        selected = non_self[np.argsort(edge_weight[non_self])[::-1][:max_edges]]
    else:
        selected = np.array([], dtype=int)

    annotations = []
    line_x, line_y, mid_x, mid_y, hover_text = [], [], [], [], []
    for edge_id in selected:
        source = int(edge_index[0, edge_id])
        target = int(edge_index[1, edge_id])
        weight = float(edge_weight[edge_id])
        x0, y0, x1, y1 = xs[source], ys[source], xs[target], ys[target]
        line_x.extend([x0, x1, None])
        line_y.extend([y0, y1, None])
        mid_x.append((x0 + x1) / 2)
        mid_y.append((y0 + y1) / 2)
        hover_text.append(f"{ALL_CHANNELS[source]} → {ALL_CHANNELS[target]}<br>TE edge weight: {weight:.5f}")
        annotations.append(
            dict(
                x=x0 + (x1 - x0) * .82, y=y0 + (y1 - y0) * .82,
                ax=x0 + (x1 - x0) * .70, ay=y0 + (y1 - y0) * .70,
                xref="x", yref="y", axref="x", ayref="y",
                showarrow=True, arrowhead=2, arrowsize=.65, arrowwidth=1.0,
                arrowcolor="rgba(67,111,165,.37)", standoff=7,
            )
        )

    fig = go.Figure()
    if line_x:
        fig.add_trace(go.Scatter(x=line_x, y=line_y, mode="lines", line=dict(color="rgba(67,111,165,.24)", width=1.15), hoverinfo="skip", showlegend=False))
        fig.add_trace(go.Scatter(x=mid_x, y=mid_y, mode="markers", marker=dict(size=8, opacity=.01), text=hover_text, hovertemplate="%{text}<extra></extra>", showlegend=False))

    fig.add_trace(
        go.Scatter(
            x=xs, y=ys, mode="markers+text", text=ALL_CHANNELS,
            textposition="middle center", textfont=dict(size=9, color="#20304a"),
            marker=dict(
                size=[25 if i == 19 else 21 for i in range(n_nodes)],
                color=["#159b77" if i == 19 else "#3977e8" for i in range(n_nodes)],
                line=dict(width=2, color="white"),
            ),
            customdata=["ECG node" if i == 19 else "EEG node" for i in range(n_nodes)],
            hovertemplate="%{text}<br>%{customdata}<extra></extra>",
            showlegend=False,
        )
    )
    fig.update_layout(title=f"Directed TE graph · strongest {len(selected)} non-self connections", annotations=annotations)
    fig.update_xaxes(visible=False, range=[-1.35, 1.35], scaleanchor="y", scaleratio=1)
    fig.update_yaxes(visible=False, range=[-1.28, 1.28])
    return _plotly_layout(fig, height=610, margin=dict(l=12, r=12, t=55, b=12))


def _download_panel(result):
    model_output = result["model_output"]
    quality = result["quality"]
    patient_id = result["patient_id"]
    safe_id = safe_filename(patient_id)
    feature_csv = result["feature_df"].to_csv(index=False).encode("utf-8")
    graph_archive = make_graph_archive(
        result["te_matrix"], result["edge_index"], result["edge_weight"], model_output["mean_attention"]
    )
    node_archive = make_node_archive(result["node_features"])
    prediction_summary = {
        "patient_id": patient_id,
        "predicted_class": model_output["predicted_class"],
        "prediction_text": model_output["prediction_text"],
        "mean_poor_outcome_score": model_output["patient_probability"],
        "clip_probability_aggregation": "arithmetic mean",
        "threshold": 0.5,
        "class_mapping": {"0": "Good outcome (CPC 1-2)", "1": "Poor outcome (CPC 3-5)"},
        "graph_source": result["graph_source_label"],
        "feature_source": result["feature_source_label"],
        "windows": result["preprocessing"]["windows"],
        "signal_qc_status": quality["signal_qc_status"],
    }
    summary_json = json.dumps(prediction_summary, indent=2)

    st.markdown('<div class="ng-section-kicker">Export your run</div>', unsafe_allow_html=True)
    st.subheader("Download results")
    st.caption("Save the tabular features, exact GAT inputs, graph structure, attention values, and prediction summary.")
    c1, c2 = st.columns(2)
    with c1:
        st.download_button("↓  Extracted features · CSV", data=feature_csv, file_name=f"{safe_id}_features.csv", mime="text/csv", use_container_width=True)
        st.download_button("↓  Node features · NPZ", data=node_archive, file_name=f"{safe_id}_node_features.npz", mime="application/octet-stream", use_container_width=True)
    with c2:
        st.download_button("↓  Graph + attention · NPZ", data=graph_archive, file_name=f"{safe_id}_graph_attention.npz", mime="application/octet-stream", use_container_width=True)
        st.download_button("↓  Prediction summary · JSON", data=summary_json, file_name=f"{safe_id}_prediction.json", mime="application/json", use_container_width=True)


def show_result(result: dict):
    import numpy as np
    import pandas as pd
    import plotly.graph_objects as go

    model_output = result["model_output"]
    probability = float(model_output["patient_probability"])
    score_good = 1.0 - probability
    quality = result["quality"]
    feature_df = result["feature_df"]
    prep = result["preprocessing"]
    feature_diag = result["feature_diagnostics"]
    node_diag = result["node_diagnostics"]

    st.markdown('<div class="ng-section-kicker">Analysis workspace</div>', unsafe_allow_html=True)
    st.markdown("## Inference results")
    if result["graph_source"] == "recording_te_proxy":
        st.warning(
            "This run uses a per-recording TE graph. The final-refit cohort-averaged TE matrix was not included with the checkpoint, so this is not an exact reproduction of the training graph."
        )
    if quality["signal_qc_status"] == "review_required":
        st.warning("Signal QC status: review required. Review the quality diagnostics before interpreting the model output.")
    elif quality["signal_qc_status"] == "unusable_signal":
        st.error("Signal QC marked this recording as unusable. The output is displayed for pipeline inspection only and must not be interpreted as a meaningful prediction.")

    c1, c2, c3, c4 = st.columns([1.15, 1.2, 1.2, 1.0])
    c1.metric("Recording ID", result["patient_id"])
    c2.metric("Poor-outcome score", f"{probability:.1%}", help="Mean of the 10-second clip sigmoid outputs; not clinically calibrated.")
    c3.metric("Model class", "Poor outcome" if model_output["predicted_class"] == 1 else "Good outcome")
    c4.metric("Clip windows", f"{feature_diag['num_epochs']}")
    st.caption(
        "Class 0 = good outcome (CPC 1–2); class 1 = poor outcome (CPC 3–5). "
        "The patient score is the arithmetic mean of the 10-second clip outputs, "
        "not a clinically calibrated probability. Research use only."
    )
    first_window = prep["windows"][0]
    last_window = prep["windows"][-1]
    st.caption(
        f"Windows: {first_window['label']} {first_window['segment_relative_path']} "
        f"samples {first_window['start']}–{first_window['end']}; "
        f"{last_window['label']} {last_window['segment_relative_path']} "
        f"samples {last_window['start']}–{last_window['end']}."
    )
    if result.get("partial_run"):
        st.warning(
            "PARTIAL result — single time range; "
            f"{feature_diag['num_epochs']} clips. The uploaded folder contains only "
            "one acquisition time range, so one 5-minute window was scored instead "
            "of the full 60 clips. Upload the remaining time range for a complete run."
        )
    st.caption(f"Feature source: {result['feature_source_label']}.")

    overview_tab, feature_tab, graph_tab, diagnostics_tab, downloads_tab = st.tabs(
        ["✦  Overview", "⌁  Signals & features", "◎  Graph explorer", "✓  QC & diagnostics", "⇩  Downloads"]
    )

    with overview_tab:
        left, right = st.columns([1.0, 1.55], gap="large")
        with left:
            with st.container(border=True):
                st.markdown('<div class="ng-section-kicker">Patient-level output</div>', unsafe_allow_html=True)
                gauge = go.Figure(
                    go.Indicator(
                        mode="gauge+number", value=probability * 100,
                        number={"suffix": "%", "font": {"size": 42, "color": "#1b2d49"}},
                        title={"text": "Mean poor-outcome score", "font": {"size": 13, "color": "#687790"}},
                        gauge={
                            "axis": {"range": [0, 100], "ticksuffix": "%", "tickcolor": "#96a3b7", "tickfont": {"size": 10}},
                            "bar": {"color": "#3977e8", "thickness": .24},
                            "bgcolor": "rgba(57,119,232,.07)", "borderwidth": 0,
                            "steps": [{"range": [0, 50], "color": "rgba(21,155,119,.12)"}, {"range": [50, 100], "color": "rgba(224,151,66,.12)"}],
                            "threshold": {"line": {"color": "#d58a38", "width": 3}, "thickness": .82, "value": 50},
                        },
                    )
                )
                gauge.update_layout(height=275, margin=dict(l=25, r=25, t=45, b=8), paper_bgcolor="rgba(0,0,0,0)", font={"family": "DM Sans"})
                st.plotly_chart(gauge, use_container_width=True, config={"displayModeBar": False})
                good_col, poor_col = st.columns(2)
                good_col.metric("Good-class complement", f"{score_good:.1%}")
                poor_col.metric("Poor-class score", f"{probability:.1%}")
                st.markdown('<div class="ng-soft-note">The 50% line is the model threshold, not a clinical decision boundary.</div>', unsafe_allow_html=True)

        with right:
            with st.container(border=True):
                st.markdown('<div class="ng-section-kicker">Clip-by-clip model output</div>', unsafe_allow_html=True)
                clip_df = pd.DataFrame({
                    "Clip": feature_df["Clip"].to_numpy(),
                    "Start_Time": feature_df["Start_Time"].to_numpy(),
                    "End_Time": feature_df["End_Time"].to_numpy(),
                    "Poor_outcome_score": np.asarray(model_output["clip_probabilities"], dtype=float),
                })
                clip_fig = go.Figure()
                clip_fig.add_hrect(y0=0, y1=.5, fillcolor="rgba(21,155,119,.07)", line_width=0)
                clip_fig.add_hrect(y0=.5, y1=1, fillcolor="rgba(224,151,66,.07)", line_width=0)
                clip_fig.add_hline(y=.5, line_dash="dash", line_color="#d58a38", annotation_text="0.50 threshold", annotation_position="top left")
                clip_fig.add_trace(go.Scatter(
                    x=clip_df["Start_Time"], y=clip_df["Poor_outcome_score"],
                    mode="lines+markers", name="Clip score",
                    line=dict(color="#3977e8", width=2.5),
                    marker=dict(size=8, color=np.where(clip_df["Poor_outcome_score"] >= .5, "#df9950", "#159b77"), line=dict(color="white", width=1.5)),
                    customdata=np.column_stack([clip_df["Clip"], clip_df["End_Time"]]),
                    hovertemplate="Clip %{customdata[0]}<br>Time: %{x}–%{customdata[1]} s<br>Poor score: %{y:.1%}<extra></extra>",
                ))
                clip_fig.update_layout(title="10-second clip scores", xaxis_title="Clip start time (seconds)", yaxis_title="Poor-outcome score", yaxis=dict(range=[0, 1], tickformat=".0%"))
                _plotly_layout(clip_fig, height=355)
                st.plotly_chart(clip_fig, use_container_width=True, config={"displayModeBar": False})
                st.caption("Each point represents one 10-second graph input. The patient score above is the mean of these clip scores.")

        with st.container(border=True):
            st.markdown('<div class="ng-section-kicker">Run summary</div>', unsafe_allow_html=True)
            a, b, c, d = st.columns(4)
            first_window = prep["windows"][0]
            last_window = prep["windows"][-1]
            a.metric("Window offsets", f"{first_window['offset_minutes']:.0f}/{last_window['offset_minutes']:.0f} min")
            b.metric("Source sampling rate", f"{prep['source_fs']} Hz")
            c.metric("Model sampling rate", "256 Hz")
            d.metric("TE graph edges", f"{len(result['edge_weight'])}")
            st.caption(
                "; ".join(
                    f"{window['label']}: `{window['segment_relative_path']}` samples "
                    f"{window['start']}–{window['end']} (recording hours "
                    f"{window['recording_start_hour']}–{window['recording_end_hour']})"
                    for window in prep["windows"]
                )
                + f"  ·  Graph: {result['graph_source_label']}"
            )

    with feature_tab:
        st.markdown('<div class="ng-section-kicker">Notebook-derived feature inspection</div>', unsafe_allow_html=True)
        st.subheader("EEG feature trends")
        st.plotly_chart(_build_feature_trend(feature_df), use_container_width=True, config={"displayModeBar": False})

        band_names = ["Delta", "Theta", "Alpha", "Beta"]
        selected_band = st.selectbox("Explore channel-by-channel band power", band_names, index=0)
        band_columns = [f"{channel}_{selected_band}" for channel in ALL_CHANNELS[:19] if f"{channel}_{selected_band}" in feature_df.columns]
        if band_columns:
            matrix = np.vstack([feature_df[col].to_numpy(dtype=float) for col in band_columns])
            band_fig = go.Figure(go.Heatmap(
                z=matrix, x=feature_df["Clip"], y=[col.rsplit("_", 1)[0] for col in band_columns],
                colorscale="Viridis", colorbar=dict(title="Power", thickness=12),
                hovertemplate="Channel: %{y}<br>Clip: %{x}<br>Power: %{z:.4g}<extra></extra>",
            ))
            band_fig.update_layout(title=f"{selected_band} power across EEG channels and clips", xaxis_title="10-second clip", yaxis_title="EEG channel")
            band_fig.update_yaxes(autorange="reversed")
            st.plotly_chart(_plotly_layout(band_fig, height=560, margin=dict(l=55, r=20, t=55, b=40)), use_container_width=True, config={"displayModeBar": False})

        st.subheader("Heart-rate variability")
        st.plotly_chart(_build_hrv_trend(feature_df), use_container_width=True, config={"displayModeBar": False})
        st.caption("The notebook computes HRV from the trailing 120-second RR history for each 10-second epoch. Missing HRV values remain visible as gaps in the chart.")
        with st.expander("View complete extracted feature table"):
            st.dataframe(feature_df, use_container_width=True, hide_index=True)

    with graph_tab:
        st.markdown('<div class="ng-section-kicker">20-node brain–heart graph</div>', unsafe_allow_html=True)
        st.caption(f"Graph source: {result['graph_source_label']} · 19 EEG nodes + 1 ECG node · {len(result['edge_weight'])} directed edges including self-loops.")
        graph_left, graph_right = st.columns(2, gap="large")
        with graph_left:
            st.plotly_chart(_heatmap_figure(result["te_matrix"], "Transfer Entropy matrix · 20 × 20", "TE"), use_container_width=True, config={"displayModeBar": False})
        with graph_right:
            st.plotly_chart(_heatmap_figure(model_output["mean_attention"], "Mean final-layer GAT attention", "Attention"), use_container_width=True, config={"displayModeBar": False})
        with st.container(border=True):
            st.subheader("Interactive connectivity map")
            st.caption("Directed links follow the stored source → target edge order. The slider only changes how many strongest connections are drawn; it does not modify the graph passed to the model.")
            edge_count = int(np.sum(np.asarray(result["edge_index"])[0] != np.asarray(result["edge_index"])[1]))
            max_display = max(10, min(edge_count, 100))
            selected_edges = st.slider("Visible strongest non-self connections", min_value=10, max_value=max_display, value=min(55, max_display), step=5 if max_display >= 15 else 1)
            st.plotly_chart(_build_network_figure(result["edge_index"], result["edge_weight"], selected_edges), use_container_width=True, config={"displayModeBar": False})

    with diagnostics_tab:
        st.markdown('<div class="ng-section-kicker">Preprocessing and feature quality</div>', unsafe_allow_html=True)
        status = quality["signal_qc_status"]
        if status == "passed":
            st.success("Signal QC passed")
        elif status == "review_required":
            st.warning("Signal QC requires review")
        else:
            st.error("Signal QC marked the signal unusable")

        q1, q2, q3, q4 = st.columns(4)
        q1.metric("EEG missing ratio", f"{quality['EEG_missing_ratio']:.2%}")
        q2.metric("ECG missing ratio", f"{quality['ECG_missing_ratio']:.2%}")
        q3.metric("Negligible EEG channels", len(quality["negligible_channels"]))
        q4.metric("Valid RR intervals", feature_diag["valid_rr_intervals"])

        left, right = st.columns(2, gap="large")
        with left:
            with st.container(border=True):
                st.subheader("Recording selection")
                st.write(
                    "**Selected windows**  \nOne 5-minute window per acquisition time "
                    "range, 30 clips each"
                )
                for window in prep["windows"]:
                    st.write(
                        f"**{window['label']} window**  \n{window['segment_relative_path']}  \n"
                        f"Paired ECG: {window['ecg_header_relative_path']}  \n"
                        f"Samples {window['start']}–{window['end']} at {window['source_fs']} Hz  \n"
                        f"Recording hours: {window['recording_start_hour']}–{window['recording_end_hour']}"
                    )
                st.write(f"**Model epochs**  \n{feature_diag['num_epochs']}")
        with right:
            with st.container(border=True):
                st.subheader("Feature extraction")
                st.write(f"**Detected R-peaks**  \n{feature_diag['r_peaks_detected']}")
                st.write(f"**Valid RR intervals**  \n{feature_diag['valid_rr_intervals']}")
                st.write(f"**Node tensor shape**  \n{result['node_features'].shape}")
                st.write(f"**Graph edges**  \n{len(result['edge_weight'])}")
                st.write(f"**Graph source**  \n{result['graph_source_label']}")

        if feature_diag.get("r_peak_error"):
            st.warning(feature_diag["r_peak_error"])
        if node_diag["hrv_entirely_unobserved"]:
            st.warning(
                "No observed values were available for these HRV metrics: "
                + ", ".join(node_diag["hrv_entirely_unobserved"])
                + ". They were filled with the bundled development-pool fallback medians; their validity bits remain 0."
            )
        if quality["reason_codes"]:
            st.markdown("**QC reason codes**")
            st.code("\n".join(str(item) for item in quality["reason_codes"]))
        if quality["diagnostic_warnings"]:
            st.markdown("**Diagnostic warnings**")
            for warning in quality["diagnostic_warnings"]:
                st.warning(str(warning))

    with downloads_tab:
        _download_panel(result)


st.markdown(
    """
    <div class="ng-hero">
      <div class="ng-eyebrow">Research inference workspace</div>
      <div class="ng-hero-title"> </span> EEG–ECG GAT</div>
      <div class="ng-hero-copy">A multimodal signal-to-graph workflow for EEG and ECG recordings. Validate a raw patient folder, inspect extracted features and Transfer Entropy connectivity, then run the existing trained GAT checkpoint.</div>
    </div>
    """,
    unsafe_allow_html=True,
)

with st.sidebar:
    st.markdown(
        '<div class="ng-sidebar-brand"><div class="ng-sidebar-brand-sub">EEG–ECG multimodal inference</div></div>',
        unsafe_allow_html=True,
    )
    st.markdown('<div class="ng-sidebar-label">01 · Recording</div>', unsafe_allow_html=True)
    patient_id = st.text_input("Patient / recording ID", value="recording_001")
    raw_folder_files = st.file_uploader(
        "Upload one patient's WFDB folder",
        type=["hea", "mat"],
        accept_multiple_files="directory",
        key="raw_wfdb_folder",
        help=(
            "Choose one patient folder, not individual files. Include the matching EEG/ECG .hea headers and .mat signal files. Subfolders are preserved."
        ),
    )
    if raw_folder_files:
        hea_count = sum(Path(f.name).suffix.lower() == ".hea" for f in raw_folder_files)
        mat_count = sum(Path(f.name).suffix.lower() == ".mat" for f in raw_folder_files)
        st.success(f"Folder ready · {len(raw_folder_files)} files · {hea_count} headers · {mat_count} signals")
        with st.expander("Inspect uploaded files"):
            st.code("\n".join(f.name for f in raw_folder_files))
    else:
        st.caption("Select a folder containing the patient's raw WFDB segments.")

    st.markdown('<div class="ng-sidebar-label">02 · Graph configuration</div>', unsafe_allow_html=True)
    te_upload = st.file_uploader(
        "Optional TE matrix override",
        type=["npy", "npz"],
        help=(
            "Optional override: upload a 20 × 20 TE matrix to use instead of the default CV-pool mean TE matrix."
        ),
    )
    recording_te_proxy = st.checkbox(
        "Use this recording's own TE (experimental proxy)",
        value=False,
        help=(
            "Experimental: compute TE from this single recording instead of the cohort-mean matrix used for the final refit. This does not reproduce the published graph."
        ),
    )
    if te_upload is not None:
        st.success(f"TE matrix selected · {te_upload.name}")
    elif recording_te_proxy:
        st.caption("Per-recording TE proxy selected · not an exact reproduction of the training graph.")
    else:
        st.caption("Default: the CV-pool mean TE matrix (results/connectivity) used for the final refit.")

    st.markdown('<div class="ng-sidebar-label">03 · Run</div>', unsafe_allow_html=True)
    ready = bool(raw_folder_files)
    run_clicked = st.button(
        "▶  Run inference",
        type="primary",
        disabled=not ready,
        use_container_width=True,
        help="Run validation, preprocessing, feature extraction, graph creation, and trained-model inference.",
    )
    if not ready:
        st.caption("Upload a patient folder to enable inference.")
    st.markdown("<hr style='border-color:rgba(255,255,255,.13);margin:20px 0'>", unsafe_allow_html=True)
    st.markdown("<div class='ng-sidebar-label'>Model</div>", unsafe_allow_html=True)
    st.caption("`gat_eeg_ecg_final_s42.pt`")
    st.caption("Pretrained checkpoint · evaluation mode")
    st.markdown("<div class='ng-sidebar-label'>Safety</div>", unsafe_allow_html=True)
    st.caption("Research prototype only. Not intended for diagnosis, prognosis, treatment decisions, or patient care.")

if not st.session_state.get("last_result"):
    st.markdown('<div class="ng-section-kicker">Pipeline at a glance</div>', unsafe_allow_html=True)
    steps = st.columns(6, gap="small")
    step_data = [
        ("01", "Upload", "Raw WFDB folder"),
        ("02", "Validate", "Pair + signal QC"),
        ("03", "Preprocess", "Two 5-minute windows"),
        ("04", "Features", "Notebook workflow"),
        ("05", "Graph", "TE edges + nodes"),
        ("06", "Predict", "Trained GAT .pt"),
    ]
    for col, (number, title, subtitle) in zip(steps, step_data):
        with col:
            st.markdown(
                f'<div class="ng-step"><div class="ng-step-num">{number}</div><div class="ng-step-title">{title}</div><div class="ng-step-sub">{subtitle}</div></div>',
                unsafe_allow_html=True,
            )
    st.write("")
    if not raw_folder_files:
        st.info("Start by uploading one patient's recording folder in the left panel. The original validation checks and preprocessing selection are preserved.")
    else:
        st.success("Patient folder uploaded. Review the file list in the sidebar, then select **Run inference**.")

with st.expander("Raw folder requirements and preprocessing checks", expanded=False):
    st.markdown(
        "**Upload one patient's raw recording folder** containing WFDB EEG/ECG recording segments. The app preserves its subfolder layout so each `.hea` header can resolve its referenced `.mat` signal file. It searches recursively for matching `*EEG.hea` and `*ECG.hea` pairs."
    )
    st.markdown(
        "For each segment used, the pipeline checks equal valid EEG/ECG sampling rates, equal sample lengths, the 19 required EEG channel names exactly once each, an ECG/EKG first channel, matching header comments, and valid WFDB signal shapes."
    )
    st.markdown(
        "Window selection uses the raw folder only: each recording filename carries its acquisition hour range as `<patient_id>_<start>_<end>` (for example `0354_001_005_EEG.hea`). The recordings are sorted by start hour and split into two time-range clusters at the largest gap between consecutive starts; the first eligible 5-minute window of the earliest recording in each cluster is scored, giving 30 ten-second clips per window (60 in total). No parquet file or manifest is read. If the folder holds only one time range, the run is scored from that single window and reported as a PARTIAL result (30 clips)."
    )
    st.markdown(
        "Preprocessing applies the original missing-data handling, polyphase resampling to 256 Hz, fourth-order Butterworth filters (EEG 0.5–40 Hz; ECG 0.5–100 Hz), and per-channel median/IQR EEG normalization. The raw pipeline does **not** reject ICA components."
    )


if run_clicked:
    st.session_state.pop("last_result", None)
    clean_patient_id = patient_id.strip() or "recording"
    pipeline = None
    try:
        with st.status("Running the EEG–ECG inference pipeline...", expanded=True) as status:
            status.write(
                "Loading scientific libraries and project modules (first run only)..."
            )
            pipeline = get_pipeline_components()

            status.write("1/6 — Staging the selected patient folder and discovering WFDB segments...")
            with tempfile.TemporaryDirectory(prefix="eeg_ecg_folder_upload_") as temp_folder:
                staging_root = Path(temp_folder)
                folder_summary = pipeline.stage_uploaded_wfdb_folder(
                    raw_folder_files, staging_root
                )
                pair_candidates, unmatched_headers = pipeline.discover_wfdb_pairs(
                    staging_root
                )
                status.write(
                    f"Saved {folder_summary['files_saved']} files while preserving "
                    f"folder paths; found {len(pair_candidates)} matching EEG/ECG segment pair(s)."
                )
                if unmatched_headers:
                    status.write(
                        "Ignoring EEG headers without a matching ECG header: "
                        + ", ".join(unmatched_headers)
                    )

                status.write("2/6 — Selecting the early/late 5-minute windows from the raw recording times...")
                raw_pairs = [
                    pipeline.read_wfdb_pair_paths(pair_candidate)
                    for pair_candidate in pair_candidates
                ]
                recording_patient_id = pipeline.derive_patient_id(raw_pairs, clean_patient_id)
                selected_windows = pipeline.select_inference_windows(raw_pairs, recording_patient_id)
                partial_run = len(selected_windows) == 1
                for window in selected_windows:
                    status.write(
                        f"{window['label']} window "
                        f"(recording hours {window['recording_start_hour']}–"
                        f"{window['recording_end_hour']}): "
                        f"{window['segment_relative_path']} samples "
                        f"{window['offset_samples']}–{window['end_samples']}."
                    )
                if partial_run:
                    status.write(
                        "Only one acquisition time range is present in the uploaded "
                        "folder; this is a PARTIAL run of 30 clips."
                    )


            status.write("3/6 — Applying the raw-folder preprocessing steps...")
            processed_windows, quality = pipeline.preprocess_selected_windows(selected_windows)
            status.write(
                "Preprocessed arrays: "
                + "; ".join(
                    f"{window['label']} EEG {item['eeg_clean'].shape}, "
                    f"ECG {item['ecg_clean'].shape}, mask {item['missing_mask'].shape}"
                    for window, item in zip(selected_windows, processed_windows)
                )
            )

            status.write("4/6 — Extracting 10-second EEG/ECG features using the notebook...")
            feature_frames = []
            window_masks = []
            feature_diagnostics = {
                "r_peaks_detected": 0,
                "valid_rr_intervals": 0,
                "num_epochs": 0,
                "r_peak_error": None,
            }
            for window_index, processed in enumerate(processed_windows):
                frame, diagnostics = pipeline.extract_notebook_features(
                    processed["eeg_clean"],
                    processed["ecg_clean"],
                    processed["channel_names"][:19],
                    processed["sampling_rate"],
                    clean_patient_id,
                )
                frame["Window"] = selected_windows[window_index]["label"]
                frame["Clip"] = pipeline.np.arange(
                    feature_diagnostics["num_epochs"] + 1,
                    feature_diagnostics["num_epochs"] + len(frame) + 1,
                )
                frame["Start_Time"] = frame["Start_Time"] + window_index * 300
                frame["End_Time"] = frame["End_Time"] + window_index * 300
                feature_frames.append(frame)
                window_masks.append(processed.get("missing_mask"))
                for key in ("r_peaks_detected", "valid_rr_intervals", "num_epochs"):
                    feature_diagnostics[key] += diagnostics[key]
                if diagnostics["r_peak_error"]:
                    feature_diagnostics["r_peak_error"] = diagnostics["r_peak_error"]
            feature_df = pipeline.pd.concat(feature_frames, ignore_index=True)
            status.write(
                f"Extracted {len(feature_df)} epochs; "
                f"detected {feature_diagnostics['r_peaks_detected']} R-peaks and "
                f"{feature_diagnostics['valid_rr_intervals']} valid RR intervals."
            )

            status.write("5/6 — Building the 20-node, 8-feature GAT input from the raw-folder features...")
            missing_mask = (
                pipeline.np.concatenate(window_masks, axis=1)
                if all(mask is not None for mask in window_masks)
                else None
            )
            node_features, node_diagnostics = pipeline.build_model_node_features(
                feature_df, missing_mask=missing_mask
            )
            feature_source_label = "Raw-folder re-derived notebook features"
            status.write(f"GAT input shape: {node_features.shape}; source: {feature_source_label}.")

            if te_upload is not None:
                status.write("6/6 — Loading the supplied cohort-averaged TE graph...")
                te_matrix = pipeline.load_te_matrix_upload(te_upload)
                graph_source = "uploaded_training_aggregate"
                graph_source_label = f"Uploaded cohort-averaged TE matrix ({te_upload.name})"
            elif not recording_te_proxy:
                status.write("6/6 — Loading the CV-pool mean TE matrix used for the final refit...")
                te_matrix, te_path = pipeline.load_cohort_te_matrix()
                status.write(f"Cohort-mean TE matrix: {te_path}")
                graph_source = "cohort_te_aggregate"
                graph_source_label = f"CV-pool mean TE matrix ({te_path.name})"
            else:
                status.write(
                    "6/6 — Computing this recording's mask-aware TE matrix "
                    "(20 channels, stride 4; experimental proxy)..."
                )
                progress = st.progress(0.0, text="Computing directed transfer entropy...")

                def update_te_progress(done, total):
                    progress.progress(
                        done / total,
                        text=f"Transfer entropy: source channel {done}/{total}",
                    )

                combined = {
                    "eeg_clean": pipeline.np.concatenate(
                        [item["eeg_clean"] for item in processed_windows], axis=1
                    ),
                    "ecg_clean": pipeline.np.concatenate(
                        [item["ecg_clean"] for item in processed_windows], axis=1
                    ),
                    "missing_mask": pipeline.np.concatenate(
                        [item["missing_mask"] for item in processed_windows], axis=1
                    ),
                }
                te_matrix = pipeline.compute_recording_te_matrix(combined, progress=update_te_progress)
                progress.empty()
                graph_source = "recording_te_proxy"
                graph_source_label = "Per-recording TE matrix (proxy; not cohort averaged)"

            edge_index, edge_weight = pipeline.build_graph(te_matrix)
            status.write(
                f"Built directed, weighted top-5 graph with "
                f"{edge_index.shape[1]} edges including self-loops."
            )

            status.write("Loading the bundled s42 GAT checkpoint and running clip inference...")
            model, device = get_model()
            model_output = pipeline.run_gat_inference(
                model,
                node_features,
                edge_index,
                edge_weight,
                device=device,
            )
            status.update(
                label="Inference completed.",
                state="complete",
                expanded=False,
            )

        st.session_state["last_result"] = {
            "patient_id": clean_patient_id,
            "feature_source_label": feature_source_label,
            "feature_df": feature_df,
            "feature_diagnostics": feature_diagnostics,
            "node_features": node_features,
            "node_diagnostics": node_diagnostics,
            "te_matrix": te_matrix,
            "edge_index": edge_index,
            "edge_weight": edge_weight,
            "graph_source": graph_source,
            "graph_source_label": graph_source_label,
            "partial_run": partial_run,
            "model_output": model_output,
            "preprocessing": {
                "source_fs": selected_windows[0]["source_fs"],
                "source_duration_seconds": sum(
                    window["source_duration_seconds"] for window in selected_windows
                ),
                "windows": [
                    {
                        "label": window["label"],
                        "segment_relative_path": window["segment_relative_path"],
                        "ecg_header_relative_path": window["ecg_header_relative_path"],
                        "start": window["offset_samples"],
                        "end": window["end_samples"],
                        "offset_minutes": window["offset_minutes"],
                        "source_fs": window["source_fs"],
                        "selection_source": window["selection_source"],
                        "recording_start_hour": window["recording_start_hour"],
                        "recording_end_hour": window["recording_end_hour"],
                    }
                    for window in selected_windows
                ],
            },
            "quality": quality,
        }
    except Exception as exc:
        if isinstance(exc, getattr(pipeline, "RecordingSelectionError", ())):
            st.error(str(exc))
        else:
            st.error(f"The pipeline could not complete: {type(exc).__name__}: {exc}")
        with st.expander("Technical details", expanded=False):
            st.code(traceback.format_exc())


if "last_result" in st.session_state:
    show_result(st.session_state["last_result"])

st.markdown("<div class='ng-footnote'>Pipeline source and inference logic are retained from the working folder-upload application. This interface redesign changes presentation only.</div>", unsafe_allow_html=True)
