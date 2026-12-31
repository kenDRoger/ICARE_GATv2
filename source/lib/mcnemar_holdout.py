"""Exact McNemar tests of paired classification agreement on the stored holdout.

Reads the stored holdout prediction arrays (results/predictions/holdout_*_s42.npz,
keys patient_id/outcome/prob), thresholds each arm at 0.50, and writes
results/reports/mcnemar_s42.json with the exact two-sided McNemar test
(binomial on the discordant pairs, no continuity correction) for the multimodal
GAT against the Random Forest and against the default configuration GAT,
together with the discordant counts each way, the number of patients and the
accuracy of each arm. No model is re-run and no model artefact is touched.

Run from the repository root:
    .venv/bin/python source/lib/mcnemar_holdout.py --seed 42
"""

import argparse
import json

import numpy as np
from scipy.stats import binomtest

from paths import PREDICTIONS_DIR, REPORTS_DIR, display_path

THRESHOLD = 0.50
ARMS = {
    "Multimodal GAT": "holdout_gat_eeg_ecg_s{seed}.npz",
    "Random Forest": "holdout_rf_eeg_ecg_s{seed}.npz",
    "Default Configuration GAT": "holdout_default_gat_eeg_ecg_s{seed}.npz",
}
PRIMARY = "Multimodal GAT"
COMPARATORS = ("Random Forest", "Default Configuration GAT")
METHOD = (
    "exact two-sided McNemar test (binomial on the discordant pairs, "
    "no continuity correction)"
)


def load(path):
    data = np.load(path)
    return (
        np.asarray(data["patient_id"], dtype=str),
        np.asarray(data["outcome"], dtype=int),
        np.asarray(data["prob"], dtype=float),
    )


def correct_at_threshold(outcome, prob):
    predicted = np.asarray(prob, dtype=float) >= THRESHOLD
    return predicted == np.asarray(outcome, dtype=int)


def exact_mcnemar(correct_a, correct_b):
    a_only = int(np.sum(correct_a & ~correct_b))
    b_only = int(np.sum(~correct_a & correct_b))
    discordant = a_only + b_only
    p_value = 1.0 if discordant == 0 else float(
        binomtest(a_only, discordant, 0.5).pvalue
    )
    return {
        "discordant_total": discordant,
        "first_arm_correct_second_wrong": a_only,
        "first_arm_wrong_second_correct": b_only,
        "p_value": p_value,
    }


def self_check():
    r = exact_mcnemar(
        np.array([True, False, False, False]),
        np.array([False, True, True, True]),
    )
    assert r["first_arm_correct_second_wrong"] == 1, r
    assert r["first_arm_wrong_second_correct"] == 3, r
    assert r["discordant_total"] == 4, r
    assert abs(r["p_value"] - 0.625) < 1e-12, r
    same = exact_mcnemar(np.array([True, False]), np.array([True, False]))
    assert same["discordant_total"] == 0 and same["p_value"] == 1.0, same


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    self_check()

    outcomes = {}
    correct = {}
    arms = {}
    for label, pattern in ARMS.items():
        path = PREDICTIONS_DIR / pattern.format(seed=args.seed)
        if not path.exists():
            raise FileNotFoundError(f"missing {path}")
        patient_id, outcome, prob = load(path)
        outcomes[label] = (patient_id, outcome)
        correct[label] = correct_at_threshold(outcome, prob)
        arms[label] = {
            "predictions": display_path(path),
            "n_patients": int(len(outcome)),
            "n_positive": int(np.sum(outcome == 1)),
            "n_negative": int(np.sum(outcome == 0)),
            "accuracy": float(np.mean(correct[label])),
            "n_correct": int(np.sum(correct[label])),
        }
        print(
            f"{label:26s} n={len(outcome):2d} "
            f"correct={np.sum(correct[label]):2d} "
            f"acc={arms[label]['accuracy']:.4f}"
        )

    reference = outcomes[PRIMARY]
    for label in COMPARATORS:
        patient_id, outcome = outcomes[label]
        if not np.array_equal(patient_id, reference[0]):
            raise RuntimeError(f"holdout patient sets differ: {PRIMARY} vs {label}")
        if not np.array_equal(outcome, reference[1]):
            raise RuntimeError(f"holdout labels differ: {PRIMARY} vs {label}")

    comparisons = {}
    for label in COMPARATORS:
        test = exact_mcnemar(correct[PRIMARY], correct[label])
        test.update({
            "first_arm": PRIMARY,
            "second_arm": label,
            "n_patients": arms[PRIMARY]["n_patients"],
            "first_arm_accuracy": arms[PRIMARY]["accuracy"],
            "second_arm_accuracy": arms[label]["accuracy"],
        })
        comparisons[f"{PRIMARY} vs {label}"] = test
        print(
            f"{PRIMARY} vs {label:26s} "
            f"discordant={test['discordant_total']:2d} "
            f"({test['first_arm_correct_second_wrong']} vs "
            f"{test['first_arm_wrong_second_correct']}) "
            f"p={test['p_value']:.6g}"
        )

    payload = {
        "tool": "mcnemar_holdout",
        "seed": args.seed,
        "threshold": THRESHOLD,
        "method": METHOD,
        "positive_class": "poor outcome (CPC 3-5)",
        "source": "{}/holdout_*_s{seed}.npz (keys: patient_id, outcome, prob)".format(
            display_path(PREDICTIONS_DIR), seed=args.seed
        ),
        "arms": arms,
        "comparisons": comparisons,
    }
    out = REPORTS_DIR / f"mcnemar_s{args.seed}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {display_path(out)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
