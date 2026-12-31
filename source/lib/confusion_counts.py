
import json
from pathlib import Path

import numpy as np

from paths import PREDICTIONS_DIR, REPORTS_DIR


def _rel(path):
    try:
        return str(Path(path).resolve().relative_to(Path.cwd().resolve()))
    except ValueError:
        return str(path)


THRESHOLD = 0.50
OUTPUT = REPORTS_DIR / "confusion_counts_s42.json"
MODELS = {
    "Multimodal GAT": ("holdout_gat_eeg_ecg_s42.npz", "holdout_gat_eeg_ecg_s42.json"),
    "EEG-only GAT": ("holdout_gat_eeg_s42.npz", "holdout_gat_eeg_s42.json"),
    "ECG-only GAT": ("holdout_gat_ecg_s42.npz", "holdout_gat_ecg_s42.json"),
    "Random Forest": ("holdout_rf_eeg_ecg_s42.npz", "holdout_rf_eeg_ecg_s42.json"),
    "1-D ResNet": ("holdout_resnet_eeg_ecg_s42.npz", "holdout_resnet_eeg_ecg_s42.json"),
    "Tuned 1-D ResNet": (
        "holdout_resnet_tuned_eeg_ecg_s42.npz",
        "holdout_resnet_tuned_eeg_ecg_s42.json",
    ),
    "Tuned Random Forest": (
        "holdout_rf_tuned_eeg_ecg_s42.npz",
        "holdout_rf_tuned_eeg_ecg_s42.json",
    ),
    "Default Configuration GAT": (
        "holdout_default_gat_eeg_ecg_s42.npz",
        "default_gat_eeg_ecg_s42.json",
    ),
}
METRICS_KEY = {"default_gat_eeg_ecg_s42.json": "holdout_metrics"}
TOLERANCE = 1e-4
DERIVED_KEYS = ("sensitivity", "specificity", "balanced_accuracy")


def confusion_counts(outcome, prob, threshold=THRESHOLD):
    outcome = np.asarray(outcome, dtype=int)
    predicted = (np.asarray(prob, dtype=float) >= threshold).astype(int)
    positive = outcome == 1
    negative = ~positive
    return {
        "tp": int(np.sum((predicted == 1) & positive)),
        "fp": int(np.sum((predicted == 1) & negative)),
        "tn": int(np.sum((predicted == 0) & negative)),
        "fn": int(np.sum((predicted == 0) & positive)),
    }


def derived_metrics(counts):
    n = sum(counts.values())
    sensitivity = counts["tp"] / (counts["tp"] + counts["fn"])
    specificity = counts["tn"] / (counts["tn"] + counts["fp"])
    return {
        "accuracy": (counts["tp"] + counts["tn"]) / n,
        "balanced_accuracy": (sensitivity + specificity) / 2,
        "sensitivity": sensitivity,
        "specificity": specificity,
    }


def published_metrics(report):
    payload = json.loads((REPORTS_DIR / report).read_text(encoding="utf-8"))
    return payload[METRICS_KEY[report]] if report in METRICS_KEY else payload


def self_check():
    counts = confusion_counts([1, 1, 0, 0], [0.6, 0.4, 0.7, 0.2])
    assert counts == {"tp": 1, "fp": 1, "tn": 1, "fn": 1}, counts
    metrics = derived_metrics(counts)
    assert abs(metrics["accuracy"] - 0.5) < 1e-12
    assert abs(metrics["balanced_accuracy"] - 0.5) < 1e-12
    assert sum(confusion_counts([0, 1], [0.9, 0.1]).values()) == 2


def main():
    self_check()
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    models = {}
    disagreements = []
    for label, (npz_name, report_name) in MODELS.items():
        data = np.load(PREDICTIONS_DIR / npz_name)
        counts = confusion_counts(data["outcome"], data["prob"])
        derived = derived_metrics(counts)
        published = published_metrics(report_name)
        check = {}
        for key in DERIVED_KEYS:
            match = abs(derived[key] - published[key]) <= TOLERANCE
            check[key] = {
                "published": published[key],
                "counts_derived": round(derived[key], 4),
                "match": match,
            }
            if not match:
                disagreements.append(
                    {
                        "model": label,
                        "metric": key,
                        "published": published[key],
                        "counts_derived": derived[key],
                    }
                )
        models[label] = {
            "predictions": _rel(PREDICTIONS_DIR / npz_name),
            "report": _rel(REPORTS_DIR / report_name),
            "n_patients": int(len(data["outcome"])),
            "n_positive": int(np.sum(data["outcome"] == 1)),
            "n_negative": int(np.sum(data["outcome"] == 0)),
            "counts": counts,
            "accuracy": round(derived["accuracy"], 4),
            "balanced_accuracy": round(derived["balanced_accuracy"], 4),
            "published_check": check,
        }
        print(
            f"{label:26s} tp={counts['tp']:2d} fp={counts['fp']:2d} "
            f"tn={counts['tn']:2d} fn={counts['fn']:2d} "
            f"acc={derived['accuracy']:.4f} bal={derived['balanced_accuracy']:.4f} "
            f"check={'ok' if all(c['match'] for c in check.values()) else 'MISMATCH'}"
        )

    payload = {
        "threshold": THRESHOLD,
        "positive_class": "poor outcome (CPC 3-5)",
        "source": f"{_rel(PREDICTIONS_DIR)}/holdout_*_s42.npz (keys: patient_id, outcome, prob)",
        "models": models,
        "disagreements": disagreements,
    }
    OUTPUT.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    if disagreements:
        print(f"DISAGREEMENTS: {json.dumps(disagreements, indent=2)}")
    else:
        print(f"all {len(MODELS)} rows agree with their published holdout metrics")
    print(f"wrote {OUTPUT}")
    return 1 if disagreements else 0


if __name__ == "__main__":
    raise SystemExit(main())
