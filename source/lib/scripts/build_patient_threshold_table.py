#!/usr/bin/env python3
"""Per-patient threshold-status table for the multimodal GAT holdout (Guron 12).

Reads the committed holdout predictions and reports the classification of all 54
patients at the 0.50 operating point used by the appendix and at the transported
threshold 0.60858. Both sets of counts are checked against the committed reports
before anything is written; a mismatch aborts with exit 1 and writes no artifact.

Usage:
  python scripts/build_patient_threshold_table.py [--self-check]

--self-check exercises the cluster counting on a synthetic array and exits.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from paths import PREDICTIONS_DIR, REPORTS_DIR, display_path  # noqa: E402

PREDICTIONS = PREDICTIONS_DIR / "holdout_gat_eeg_ecg_s42.npz"
CONFUSION = REPORTS_DIR / "confusion_counts_s42.json"
EVAL = REPORTS_DIR / "eval_gat_eeg_ecg_s42.json"
ARTIFACT = REPORTS_DIR / "patient_threshold_status_s42.json"

THRESHOLD_050 = 0.5
THRESHOLD_SEL = 0.60858
THRESHOLD_SEL_EXACT = 0.6085795149207115
MARGINS = (0.01, 0.05, 0.10)


def counts(prob, outcome, threshold):
    pred = prob >= threshold
    return {
        "tp": int((pred & (outcome == 1)).sum()),
        "fp": int((pred & (outcome == 0)).sum()),
        "tn": int((~pred & (outcome == 0)).sum()),
        "fn": int((~pred & (outcome == 1)).sum()),
    }


def cluster(prob, outcome, threshold):
    neg = threshold - prob[(outcome == 1) & (prob < threshold)]
    return {
        "n": int(neg.size),
        "median_gap": round(float(np.median(neg)), 4) if neg.size else None,
        "max_gap": round(float(neg.max()), 4) if neg.size else None,
        "within": {f"{m:g}": int((neg <= m).sum()) for m in MARGINS},
    }


def self_check():
    prob = np.array([0.40, 0.60, 0.63, 0.638, 0.639])
    outcome = np.array([1, 1, 1, 1, 0])
    got = counts(prob, outcome, THRESHOLD_SEL_EXACT)
    assert got == {"tp": 2, "fp": 1, "tn": 0, "fn": 2}, got
    got = cluster(prob, outcome, THRESHOLD_SEL_EXACT)
    assert got["n"] == 2 and got["within"] == {"0.01": 1, "0.05": 1, "0.1": 1}, got
    print("self-check ok")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-check", action="store_true")
    args = parser.parse_args()
    if args.self_check:
        self_check()
        return 0

    data = np.load(PREDICTIONS, allow_pickle=True)
    pid, outcome, prob = data["patient_id"], data["outcome"], data["prob"]

    got_050 = counts(prob, outcome, THRESHOLD_050)
    got_sel = counts(prob, outcome, THRESHOLD_SEL_EXACT)

    report_050 = json.loads(CONFUSION.read_text())
    want_050 = report_050["models"]["Multimodal GAT"]["counts"]
    want_sel = json.loads(EVAL.read_text())["clinical"]["op_3"]["test"]
    want_sel = {k: want_sel[k] for k in ("tp", "fp", "tn", "fn")}

    problems = []
    if got_050 != want_050:
        problems.append(f"0.50: recomputed {got_050} != committed {want_050}")
    if got_sel != want_sel:
        problems.append(f"0.60858: recomputed {got_sel} != committed {want_sel}")
    if problems:
        print("ABORT: stored probabilities do not reproduce the committed counts",
              file=sys.stderr)
        for p in problems:
            print("  " + p, file=sys.stderr)
        return 1

    order = np.argsort(-prob, kind="stable")
    patients = [
        {
            "patient_id": str(pid[i]),
            "outcome": int(outcome[i]),
            "outcome_label": "Poor" if outcome[i] == 1 else "Good",
            "probability": round(float(prob[i]), 4),
            "class_050": int(prob[i] >= THRESHOLD_050),
            "class_selected": int(prob[i] >= THRESHOLD_SEL_EXACT),
        }
        for i in order
    ]
    artifact = {
        "tool": "build_patient_threshold_table",
        "source": display_path(PREDICTIONS),
        "model": "gat",
        "modality": "eeg_ecg",
        "seed": 42,
        "positive_class": "poor outcome (CPC 3-5)",
        "threshold_050": THRESHOLD_050,
        "threshold_selected": THRESHOLD_SEL,
        "threshold_selected_exact": THRESHOLD_SEL_EXACT,
        "verified_against": {
            "0.50": display_path(CONFUSION),
            "0.60858": display_path(EVAL) + " (clinical.op_3.test)",
        },
        "counts": {"0.50": got_050, "0.60858": got_sel},
        "false_negative_clustering": cluster(prob, outcome, THRESHOLD_SEL_EXACT),
        "margins": list(MARGINS),
        "patients": patients,
    }
    ARTIFACT.write_text(json.dumps(artifact, indent=2) + "\n")

    print(f"counts at 0.50:   {got_050}")
    print(f"counts at 0.60858: {got_sel}")
    cl = artifact["false_negative_clustering"]
    print(f"false negatives within margin of 0.60858: {cl['within']} "
          f"of {cl['n']}, median gap {cl['median_gap']}")
    print()
    print("| Patient | True outcome | P(Poor) | Class at 0.50 | Class at 0.60858 |")
    print("|---|---|---|---|---|")
    for r in patients:
        print(f"| {r['patient_id']} | {r['outcome_label']} | {r['probability']:.4f} "
              f"| {r['class_050']} | {r['class_selected']} |")
    return 0


if __name__ == "__main__":
    sys.exit(main())
