#!/usr/bin/env python3
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import pearsonr, spearmanr

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from paths import PLOTS_DIR, REPORTS_DIR, display_path  # noqa: E402

OCC = REPORTS_DIR / "occlusion_gat_eeg_ecg_s42.json"
ATT = REPORTS_DIR / "attention_arms_s42.json"
OUT = PLOTS_DIR / "occlusion_vs_attention_s42.png"
REPORT = REPORTS_DIR / "occlusion_vs_attention_correlations_s42.json"



def main():
    occ = json.loads(OCC.read_text())
    att = json.loads(ATT.read_text())["arms"]["multimodal"]

    occ_edges, att_edges = occ["edges"], att["edges"]
    occ_keys = [(e["src"], e["dst"]) for e in occ_edges]
    att_keys = [(e["src"], e["dst"]) for e in att_edges]
    if len(occ_edges) != len(att_edges) or occ_keys != att_keys:
        raise SystemExit(
            "ABORT: edge sets do not pair one to one "
            f"(occlusion {len(occ_edges)} edges, attention {len(att_edges)} edges)"
        )
    for oe, ae in zip(occ_edges, att_edges):
        if oe["self_loop"] != ae["self_loop"] or oe["weight"] != ae["weight"]:
            raise SystemExit(
                f"ABORT: edge mismatch at index {oe['index']} "
                f"({oe['src_name']}->{oe['dst_name']})"
            )

    off = [i for i, e in enumerate(occ_edges) if not e["self_loop"]]
    patients = occ["patients"]
    per_patient = []
    for p in patients:
        att_p = [att_edges[i]["attention"][p] for i in off]
        abs_dp_p = [abs(occ["edge_deltas"][p][i]) for i in off]
        per_patient.append(spearmanr(att_p, abs_dp_p).statistic)
    rec = occ["attention_vs_occlusion"]
    for name, val in (
        ("mean", float(np.mean(per_patient))),
        ("median", float(np.median(per_patient))),
        ("min", float(np.min(per_patient))),
        ("max", float(np.max(per_patient))),
    ):
        if abs(val - rec[name]) > 1e-9:
            raise SystemExit(
                f"ABORT: recorded {name}={rec[name]} != recomputed {val}"
            )

    mean_att = np.array([att_edges[i]["mean_attention"] for i in off])
    mean_abs_dp = np.array([occ_edges[i]["mean_abs_dP"] for i in off])
    te_weight = np.array([occ_edges[i]["weight"] for i in off])
    labels = [f"{occ_edges[i]['src_name']}\u2192{occ_edges[i]['dst_name']}" for i in off]

    correlations = {
        "panel_a": {
            "spearman": float(spearmanr(mean_att, mean_abs_dp).statistic),
            "pearson": float(pearsonr(mean_att, mean_abs_dp).statistic),
        },
        "panel_b": {
            "spearman": float(spearmanr(te_weight, mean_abs_dp).statistic),
            "pearson": float(pearsonr(te_weight, mean_abs_dp).statistic),
        },
    }
    for panel, stats in correlations.items():
        for method, val in stats.items():
            if not np.isfinite(val):
                raise SystemExit(
                    f"ABORT: {panel} {method} is not finite ({val})"
                )

    report = {
        "seed": occ["seed"],
        "definition": "cohort-mean points over off-diagonal edges",
        "n_edges": len(off),
        "n_edges_total": len(occ_edges),
        "n_patients": len(patients),
        "panel_a": {"x": "mean |dP|", "y": "cohort mean attention", **correlations["panel_a"]},
        "panel_b": {"x": "mean |dP|", "y": "normalized TE edge weight", **correlations["panel_b"]},
        "source_artifacts": [display_path(OCC), display_path(ATT)],
    }
    REPORT.write_text(json.dumps(report, indent=2) + "\n")

    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(11, 4.5), dpi=150)

    ax_a.scatter(mean_abs_dp, mean_att, s=22, alpha=0.75, color="#1f77b4")
    ax_a.set_xscale("log")
    ax_a.set_xlabel("Mean |dP| (edge occlusion, log scale)")
    ax_a.set_ylabel("Cohort mean attention")
    ax_a.set_title("A. Mean attention vs mean |dP|")
    top_a = labels[int(np.argmax(mean_abs_dp))]
    ax_a.annotate(
        top_a,
        (mean_abs_dp.max(), mean_att[np.argmax(mean_abs_dp)]),
        xytext=(-8, 8), textcoords="offset points", fontsize=8, ha="right",
    )

    ax_b.scatter(mean_abs_dp, te_weight, s=22, alpha=0.75, color="#d62728")
    ax_b.set_xscale("log")
    ax_b.set_xlabel("Mean |dP| (edge occlusion, log scale)")
    ax_b.set_ylabel("Normalized TE edge weight")
    ax_b.set_title("B. Normalized TE weight vs mean |dP|")
    ax_b.annotate(
        top_a,
        (mean_abs_dp.max(), te_weight[np.argmax(mean_abs_dp)]),
        xytext=(-8, 8), textcoords="offset points", fontsize=8, ha="right",
    )

    for ax in (ax_a, ax_b):
        ax.grid(True, alpha=0.25, which="both")
    fig.suptitle(f"Off-diagonal edges, n={len(off)} edges over {len(patients)} patients (seed 42)")
    fig.tight_layout()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, bbox_inches="tight")
    plt.close(fig)

    print(f"paired edges: {len(occ_edges)} total, {len(off)} off-diagonal")
    print(
        "per-patient Spearman attention vs |dP|: "
        f"mean={np.mean(per_patient):+.6f} median={np.median(per_patient):+.6f} "
        f"min={np.min(per_patient):+.6f} max={np.max(per_patient):+.6f} "
        f"n={len(per_patient)} (matches recorded)"
    )
    for panel in ("panel_a", "panel_b"):
        s, p = correlations[panel]["spearman"], correlations[panel]["pearson"]
        print(f"{panel} cohort-mean vs mean |dP|: spearman={s:+.6f} pearson={p:+.6f}")
    print(f"wrote {display_path(REPORT)}")
    print(f"wrote {display_path(OUT)}")


if __name__ == "__main__":
    main()
