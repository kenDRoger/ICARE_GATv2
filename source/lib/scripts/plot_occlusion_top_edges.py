from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from paths import PLOTS_DIR, REPORTS_DIR  # noqa: E402

REPORT = REPORTS_DIR / "occlusion_gat_eeg_ecg_s42.json"
OUT = PLOTS_DIR / "occlusion_top_edges_s42.png"
EXPECTED_PATIENTS = 54


def main() -> None:
    data = json.loads(REPORT.read_text())

    if data["n_patients"] != EXPECTED_PATIENTS or len(data["patients"]) != EXPECTED_PATIENTS:
        raise SystemExit(
            f"patient count mismatch: n_patients={data['n_patients']} "
            f"len(patients)={len(data['patients'])}, expected {EXPECTED_PATIENTS}"
        )

    top = data["top_edges"]
    if not top:
        raise SystemExit("top_edges is empty")
    lead = top[0]
    recomputed = sum(abs(d[lead["index"]]) for d in data["edge_deltas"].values()) / len(
        data["patients"]
    )
    if abs(lead["mean_abs_dP"] - recomputed) > 1e-9:
        raise SystemExit(
            f"stored top mean |dP| {lead['mean_abs_dP']} != recomputed {recomputed}"
        )

    edges = [f"{e['src_name']}→{e['dst_name']}" for e in top]
    values = [e["mean_abs_dP"] for e in top]

    fig, ax = plt.subplots(figsize=(7.5, 0.38 * len(edges) + 1.4))
    y = list(range(len(edges)))
    ax.barh(y, values, color="#3b6fb6")
    ax.set_yticks(y)
    ax.set_yticklabels(edges)
    ax.invert_yaxis()
    ax.set_xlabel("Mean |dP| per edge")
    ax.set_title(
        f"Top edge-occlusion attributions (n = {data['n_patients']} holdout patients)"
    )
    ax.grid(axis="x", alpha=0.3)
    for yi, v in zip(y, values):
        ax.text(v, yi, f" {v:.4f}", va="center", fontsize=8)
    ax.set_xlim(0, max(values) * 1.18)
    fig.tight_layout()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=150)
    plt.close(fig)
    print(
        f"wrote {OUT} ({len(edges)} edges, top "
        f"{lead['src_name']}→{lead['dst_name']} = {lead['mean_abs_dP']:.4f})"
    )


if __name__ == "__main__":
    main()
