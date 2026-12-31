
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paths import PREDICTIONS_DIR, REPORTS_DIR  # noqa: E402
from stats import bootstrap_auc_diff_ci, delong_test  # noqa: E402

N_BOOT = 1000
SEED = 42
PREDICTIONS = PREDICTIONS_DIR
OUTPUT = REPORTS_DIR / "holdout_diff_ci_tuned_rf_s42.json"
FAMILY_REPORT = REPORTS_DIR / "holdout_diff_ci_s42.json"
PRIMARY = ("holdout_gat_eeg_ecg_s{seed}.npz", "holdout_gat_eeg_ecg_s{seed}.json")
TUNED_RF = ("holdout_rf_tuned_eeg_ecg_s{seed}.npz", "holdout_rf_tuned_eeg_ecg_s{seed}.json")
TOLERANCE = 1e-4


def _rel(path):
    try:
        return str(Path(path).resolve().relative_to(Path.cwd().resolve()))
    except ValueError:
        return str(path)


def load(pattern, root):
    data = np.load(root / pattern.format(seed=SEED))
    return (
        np.asarray(data["patient_id"], dtype=str),
        np.asarray(data["outcome"], dtype=int),
        np.asarray(data["prob"], dtype=float),
    )


def published(pattern, root):
    return json.loads((root / pattern.format(seed=SEED)).read_text(encoding="utf-8"))


def main():
    ids_a, y_a, p_a = load(PRIMARY[0], PREDICTIONS)
    ids_b, y_b, p_b = load(TUNED_RF[0], PREDICTIONS)
    if not np.array_equal(ids_a, ids_b) or not np.array_equal(y_a, y_b):
        raise RuntimeError("holdout patients or labels differ between the two arms")
    if np.unique(y_a).size != 2:
        raise ValueError("holdout contains a single class; AUC is undefined")

    gat = delong_test(y_a, p_a, p_b)
    ci = bootstrap_auc_diff_ci(y_a, p_a, p_b, n_boot=N_BOOT, seed=SEED)
    if ci is None:
        raise ValueError("paired bootstrap returned no interval")

    for label, pattern, auc in (
        ("Multimodal GAT", PRIMARY[1], gat["auc1"]),
        ("Tuned Random Forest", TUNED_RF[1], gat["auc2"]),
    ):
        reported = published(pattern, REPORTS_DIR)["auc"]
        if abs(auc - reported) > TOLERANCE:
            raise RuntimeError(f"{label} AUC {auc} disagrees with published {reported}")

    family = json.loads(FAMILY_REPORT.read_text(encoding="utf-8"))
    family_row = next(
        (
            c for c in family["holm_family"]["comparisons"]
            if c["dataset"] == "test" and c["comparison"] == "rf_tuned:eeg_ecg"
        ),
        None,
    )
    if family_row is None:
        raise RuntimeError("tuned Random Forest row missing from Holm family")
    if abs(family_row["p_raw"] - gat["p_two_sided"]) > 1e-12:
        raise RuntimeError("tuned Random Forest p-value disagrees with Holm family")

    row = {
        "name": "Multimodal GAT vs Tuned Random Forest",
        "auc_primary": gat["auc1"],
        "auc_comparator": gat["auc2"],
        "difference_primary_minus_comparator": gat["diff"],
        "ci95": [ci["lo"], ci["hi"]],
        "half_width": (ci["hi"] - ci["lo"]) / 2.0,
        "delong_p": gat["p_two_sided"],
        "n_patients": int(y_a.size),
        "n_boot": ci.get("n_boot", N_BOOT),
        "seed": SEED,
        "in_holm_family": True,
        "holm_n_tests": family["holm_family"]["n_tests"],
        "p_holm": family_row["p_holm"],
        "holm_family_artifact": _rel(FAMILY_REPORT),
        "predictions": {
            "primary": _rel(PREDICTIONS / PRIMARY[0].format(seed=SEED)),
            "comparator": _rel(PREDICTIONS / TUNED_RF[0].format(seed=SEED)),
        },
    }
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(row, indent=2) + "\n", encoding="utf-8")
    print(
        f"AUC {gat['auc1']:.4f} vs {gat['auc2']:.4f}  "
        f"diff {gat['diff']:+.4f}  CI ({ci['lo']:+.4f}, {ci['hi']:+.4f})  "
        f"DeLong p {gat['p_two_sided']:.4f}"
    )
    print(f"wrote {OUTPUT}")


if __name__ == "__main__":
    main()
