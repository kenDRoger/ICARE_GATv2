
import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from confusion_counts import confusion_counts  # noqa: E402
from paths import PREDICTIONS_DIR, REPORTS_DIR, display_path  # noqa: E402

OUTPUT = REPORTS_DIR / "modality_probability_spread_s42.json"
CONFUSION_COUNTS = REPORTS_DIR / "confusion_counts_s42.json"
THRESHOLD = 0.50
NEAR_CONSTANT_SPAN = 0.01
ARMS = {
    "Multimodal GAT": "holdout_gat_eeg_ecg_s42.npz",
    "EEG-only GAT": "holdout_gat_eeg_s42.npz",
    "ECG-only GAT": "holdout_gat_ecg_s42.npz",
    "Random Forest": "holdout_rf_eeg_ecg_s42.npz",
    "1-D ResNet": "holdout_resnet_eeg_ecg_s42.npz",
    "Tuned 1-D ResNet": "holdout_resnet_tuned_eeg_ecg_s42.npz",
    "Default Configuration GAT": "holdout_default_gat_eeg_ecg_s42.npz",
}
CLAIMED_BAND = (0.503497, 0.503587)
BAND_TOLERANCE = 1e-6
CLAIM_CITED = (
    PREDICTIONS_DIR / "patients_gat_eeg_s42.csv",
    PREDICTIONS_DIR / "patients_gat_ecg_s42.csv",
    REPORTS_DIR / "eval_gat_eeg_s42.json",
    REPORTS_DIR / "eval_gat_ecg_s42.json",
)


def stored_probabilities():
    for npz_path in sorted(PREDICTIONS_DIR.glob("*.npz")):
        with np.load(npz_path) as data:
            if "prob" in data.files:
                yield display_path(npz_path), np.asarray(
                    data["prob"], dtype=float
                )
    for csv_path in sorted(PREDICTIONS_DIR.glob("patients_*.csv")):
        with csv_path.open(newline="", encoding="utf-8") as handle:
            values = [row["probability"] for row in csv.DictReader(handle)]
        yield display_path(csv_path), np.asarray(values, dtype=float)
    for json_path in sorted(PREDICTIONS_DIR.glob("patients_*.json")):
        rows = json.loads(json_path.read_text(encoding="utf-8"))
        values = [row["probability"] for row in rows]
        yield display_path(json_path), np.asarray(values, dtype=float)


def spread(outcome, prob):
    outcome = np.asarray(outcome, dtype=int)
    prob = np.asarray(prob, dtype=float)
    counts = confusion_counts(outcome, prob, threshold=THRESHOLD)
    return {
        "min": float(prob.min()),
        "max": float(prob.max()),
        "span": float(prob.max() - prob.min()),
        "correct_poor": counts["tp"],
        "correct_good": counts["tn"],
        "n_poor": int(np.sum(outcome == 1)),
        "n_good": int(np.sum(outcome == 0)),
    }


def earlier_claim_check():
    scanned = []
    for path, values in stored_probabilities():
        scanned.append(
            {
                "file": path,
                "n": int(values.size),
                "min": float(values.min()),
                "max": float(values.max()),
                "span": float(values.max() - values.min()),
            }
        )
    matches = [
        row
        for row in scanned
        if abs(row["min"] - CLAIMED_BAND[0]) <= BAND_TOLERANCE
        and abs(row["max"] - CLAIMED_BAND[1]) <= BAND_TOLERANCE
    ]
    cited = [
        {"file": display_path(path), "present": path.exists()}
        for path in CLAIM_CITED
    ]
    narrowest = min(scanned, key=lambda row: row["span"]) if scanned else None
    return {
        "checked": f"every stored probability array under "
        f"{display_path(PREDICTIONS_DIR)}, "
        "plus the artifacts the earlier claim cites",
        "stored_files_scanned": len(scanned),
        "narrowest_stored_band": narrowest,
        "cited_artifacts": cited,
        "supported_by_stored_file": bool(matches),
        "supporting_files": [row["file"] for row in matches],
        "number_reported": None if not matches else matches[0],
        "note": None
        if matches
        else "No stored prediction file carries the earlier collapsed band, "
        "so the earlier span is not repeated here.",
    }


def published_counts_check(arms):
    if not CONFUSION_COUNTS.exists():
        return {"available": False, "disagreements": []}
    committed = json.loads(CONFUSION_COUNTS.read_text(encoding="utf-8"))["models"]
    disagreements = []
    for label, row in arms.items():
        counts = committed[label]["counts"]
        if row["correct_poor"] != counts["tp"] or row["correct_good"] != counts["tn"]:
            disagreements.append(
                {
                    "arm": label,
                    "derived": [row["correct_poor"], row["correct_good"]],
                    "committed": [counts["tp"], counts["tn"]],
                }
            )
    return {"available": True, "disagreements": disagreements}


def self_check():
    counts = confusion_counts([1, 1, 0, 0], [0.6, 0.4, 0.7, 0.2])
    assert counts == {"tp": 1, "fp": 1, "tn": 1, "fn": 1}, counts
    row = spread([1, 1, 0, 0], [0.6, 0.4, 0.7, 0.2])
    assert row["min"] == 0.2 and row["max"] == 0.7, row
    assert abs(row["span"] - 0.5) < 1e-12, row
    assert (row["correct_poor"], row["correct_good"]) == (1, 1), row
    assert (row["n_poor"], row["n_good"]) == (2, 2), row
    assert spread([1], [0.5])["correct_poor"] == 1
    assert spread([1], [0.4999])["correct_good"] == 0
    assert spread([0], [0.4999])["correct_good"] == 1


def main():
    self_check()
    rows = {}
    for label, npz_name in ARMS.items():
        data = np.load(PREDICTIONS_DIR / npz_name)
        row = spread(data["outcome"], data["prob"])
        row["arm"] = label
        row["predictions"] = display_path(PREDICTIONS_DIR / npz_name)
        row["n_patients"] = int(data["outcome"].size)
        row["near_constant"] = row["span"] < NEAR_CONSTANT_SPAN
        rows[label] = row

    ordered = [rows[label] for label in sorted(rows, key=lambda k: rows[k]["span"])]
    for row in ordered:
        print(
            f"{row['arm']:26s} min={row['min']:.6f} max={row['max']:.6f} "
            f"span={row['span']:.6f} correct_poor={row['correct_poor']:2d} "
            f"correct_good={row['correct_good']:2d}"
        )

    below = [row["arm"] for row in ordered if row["near_constant"]]
    claim = earlier_claim_check()
    check = published_counts_check(rows)
    payload = {
        "tool": "scripts/modality_probability_spread.py",
        "seed": 42,
        "threshold": THRESHOLD,
        "positive_class": "poor outcome (CPC 3-5)",
        "source": f"{display_path(PREDICTIONS_DIR)}/holdout_*_s42.npz "
        "(keys: patient_id, outcome, prob)",
        "ordering": "ascending span, so a near-constant arm would appear first",
        "near_constant_span_below": NEAR_CONSTANT_SPAN,
        "arms": ordered,
        "arms_below_0_01_span": below,
        "earlier_claim_check": claim,
        "published_counts_check": check,
    }
    OUTPUT.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"arms with span < {NEAR_CONSTANT_SPAN}: {below or 'none'}")
    print(f"earlier band supported by a stored file: {claim['supported_by_stored_file']}")
    print(f"wrote {display_path(OUTPUT)}")
    return 1 if check["disagreements"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
