
import json

import numpy as np

from paths import PREDICTIONS_DIR, REPORTS_DIR, display_path

SOURCE = PREDICTIONS_DIR / "holdout_gat_eeg_ecg_s42.npz"
OUTPUT = REPORTS_DIR / "prob_overlap_s42.json"
GROUPS = {0: "good_outcome", 1: "poor_outcome"}
DECIMALS = 4


def group_stats(outcome, prob, label):
    values = np.asarray(prob, dtype=float)[np.asarray(outcome, dtype=int) == label]
    return {
        "n": int(values.size),
        "mean": round(float(values.mean()), DECIMALS),
        "min": round(float(values.min()), DECIMALS),
        "max": round(float(values.max()), DECIMALS),
    }


def self_check():
    stats = group_stats([0, 0, 1, 1, 1], [0.1, 0.3, 0.4, 0.5, 0.6], 0)
    assert stats == {"n": 2, "mean": 0.2, "min": 0.1, "max": 0.3}, stats
    assert group_stats([0, 1], [0.1, 0.9], 1)["n"] == 1


def main():
    self_check()
    data = np.load(SOURCE)
    outcome, prob = data["outcome"], data["prob"]

    groups = {name: group_stats(outcome, prob, label)
              for label, name in GROUPS.items()}
    separation = groups["poor_outcome"]["mean"] - groups["good_outcome"]["mean"]

    assert groups["good_outcome"]["n"] + groups["poor_outcome"]["n"] == len(outcome)

    artifact = {
        "tool": "prob_overlap",
        "source": f"{display_path(SOURCE)} (keys: patient_id, outcome, prob)",
        "positive_class": "poor outcome (CPC 3-5)",
        "n_patients": int(len(outcome)),
        "groups": groups,
        "separation": round(separation, DECIMALS),
        "separation_definition": (
            "poor-outcome group mean minus good-outcome group mean"),
        "rounding": f"all values rounded to {DECIMALS} decimals",
    }

    OUTPUT.write_text(json.dumps(artifact, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(artifact, indent=2))
    print(f"wrote {display_path(OUTPUT)}")


if __name__ == "__main__":
    main()
