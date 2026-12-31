#!/usr/bin/env python3
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import calibration as cal  # noqa: E402
from paths import (  # noqa: E402
    PLOTS_DIR, PREDICTIONS_DIR, REPORTS_DIR, display_path,
)

PREDICTIONS = PREDICTIONS_DIR / "holdout_gat_eeg_ecg_s42.npz"
REPORT = REPORTS_DIR / "calibration_gat_eeg_ecg_s42.json"
PLOT = PLOTS_DIR / "calibration_gat_eeg_ecg_s42.png"
CAPTION_BRIER = 0.2311
CAPTION_ECE = 0.1482
N_BINS = 10


def calibration_bins(labels, probs, n_bins=N_BINS):
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    rows = []
    ece = 0.0
    for k in range(n_bins):
        lo, hi = float(edges[k]), float(edges[k + 1])
        if k == n_bins - 1:
            mask = (probs >= lo) & (probs <= hi)
        else:
            mask = (probs >= lo) & (probs < hi)
        n = int(mask.sum())
        if n:
            mean_pred = float(probs[mask].mean())
            empirical = float(labels[mask].mean())
            gap = abs(empirical - mean_pred)
            contribution = n / labels.size * gap
            ece += contribution
            rows.append({
                "bin": k, "lower": lo, "upper": hi, "n": n,
                "mean_predicted": mean_pred,
                "empirical_positive_rate": empirical,
                "abs_gap": float(gap),
                "ece_contribution": float(contribution),
            })
        else:
            rows.append({
                "bin": k, "lower": lo, "upper": hi, "n": 0,
                "mean_predicted": None,
                "empirical_positive_rate": None,
                "abs_gap": None,
                "ece_contribution": 0.0,
            })
    return rows, float(ece)


def render(bins, brier, ece, out_path=PLOT):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    nonempty = [b for b in bins if b["n"]]
    fig, ax = plt.subplots(figsize=(5.2, 5.0))
    ax.plot([0, 1], [0, 1], "--", color="grey", linewidth=1,
            label="Perfect calibration")
    ax.plot([b["mean_predicted"] for b in nonempty],
            [b["empirical_positive_rate"] for b in nonempty],
            marker="o", label="GAT holdout")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("Mean predicted probability")
    ax.set_ylabel("Empirical Poor-outcome rate")
    ax.set_title(f"Reliability diagram (Brier={brier:.4f}, ECE={ece:.4f})")
    ax.legend(loc="upper left")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    with np.load(PREDICTIONS) as d:
        _, probs, labels = cal._patient_level_mean(
            d["patient_id"], d["prob"], d["outcome"]
        )
    probs = np.asarray(probs, dtype=float)
    labels = np.asarray(labels, dtype=int)
    assert labels.size == 54, f"expected 54 holdout patients, got {labels.size}"
    assert np.all(np.isfinite(probs)) and np.all((probs >= 0) & (probs <= 1))

    brier = float(np.mean((probs - labels) ** 2))
    bins, ece = calibration_bins(labels, probs)
    assert sum(b["n"] for b in bins) == labels.size
    assert abs(sum(b["ece_contribution"] for b in bins) - ece) < 1e-12

    brier_matches = round(brier, 4) == CAPTION_BRIER
    ece_matches = round(ece, 4) == CAPTION_ECE
    report = {
        "model": "gat",
        "modality": "eeg_ecg",
        "seed": 42,
        "split": "holdout",
        "n_patients": int(labels.size),
        "source_predictions": display_path(PREDICTIONS),
        "metrics": {
            "brier_score": brier,
            "expected_calibration_error": ece,
        },
        "caption_claim": {
            "brier_score": CAPTION_BRIER,
            "expected_calibration_error": CAPTION_ECE,
        },
        "matches_caption": {
            "brier_score": brier_matches,
            "expected_calibration_error": ece_matches,
            "both": brier_matches and ece_matches,
        },
        "binning": {
            "scheme": "equal_width",
            "n_bins": N_BINS,
            "range": [0.0, 1.0],
            "interval_convention": "[lower, upper) except last bin [lower, upper]",
            "ece_formula": "sum_b (n_b / N) * |empirical_positive_rate_b - mean_predicted_b|",
        },
        "reliability_bins": bins,
    }
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    with open(REPORT, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)
        fh.write("\n")

    if brier_matches and ece_matches:
        render(bins, brier, ece)

    print(f"Brier={brier:.6f} (caption {CAPTION_BRIER:.4f}, match={brier_matches})")
    print(f"ECE={ece:.6f} (caption {CAPTION_ECE:.4f}, match={ece_matches})")
    print(f"report: {REPORT}")
    if not (brier_matches and ece_matches):
        print("caption mismatch; reliability diagram not rendered")
    else:
        print(f"plot: {PLOT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
