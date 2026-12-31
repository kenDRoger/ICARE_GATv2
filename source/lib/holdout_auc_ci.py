
import json
from pathlib import Path

import numpy as np

from confusion_counts import MODELS, published_metrics
from stats import _stratified_resample, bootstrap_auc_ci
from utils import compute_metrics
from paths import PREDICTIONS_DIR, REPORTS_DIR

N_BOOT = 1000
SEED = 42
OUTPUT = REPORTS_DIR / "holdout_auc_ci_s42.json"
STATS_REPORT = REPORTS_DIR / "stats_gat_eeg_ecg_s42.json"
PRIMARY = "Multimodal GAT"
TOLERANCE = 1e-4


def _rel(path):
    try:
        return str(Path(path).resolve().relative_to(Path.cwd().resolve()))
    except ValueError:
        return str(path)


def self_check():
    y = np.array([0] * 20 + [1] * 34)
    rng = np.random.default_rng(SEED)
    for _ in range(200):
        idx = _stratified_resample(y, rng)
        assert np.unique(y[idx]).size == 2, "stratified draw lost a class"
    ci = bootstrap_auc_ci(y, np.linspace(0.0, 1.0, 54), n_boot=50, seed=SEED)
    assert ci["n_boot"] == 50 and 0.0 <= ci["lo"] <= ci["hi"] <= 1.0, ci
    assert bootstrap_auc_ci(np.zeros(10), np.linspace(0, 1, 10)) is None


def arm(outcome, prob):
    y = np.asarray(outcome, dtype=int)
    p = np.asarray(prob, dtype=float)
    ci = bootstrap_auc_ci(y, p, n_boot=N_BOOT, seed=SEED)
    if ci is None:
        raise ValueError("holdout contains a single class; AUC is undefined")
    return float(compute_metrics(y, p)["auc"]), [ci["lo"], ci["hi"]]


def main():
    self_check()
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    models = {}
    disagreements = []
    for label, (npz_name, report_name) in MODELS.items():
        data = np.load(PREDICTIONS_DIR / npz_name)
        auc, ci95 = arm(data["outcome"], data["prob"])
        published = published_metrics(report_name)
        match = abs(auc - published["auc"]) <= TOLERANCE
        if not match:
            disagreements.append(
                {"model": label, "published_auc": published["auc"], "script_auc": auc}
            )
        models[label] = {
            "predictions": _rel(PREDICTIONS_DIR / npz_name),
            "report": _rel(REPORTS_DIR / report_name),
            "n_patients": int(len(data["outcome"])),
            "n_positive": int(np.sum(data["outcome"] == 1)),
            "n_negative": int(np.sum(data["outcome"] == 0)),
            "auc": auc,
            "ci95": ci95,
            "n_boot": N_BOOT,
            "seed": SEED,
            "degenerate_redraws": 0,
            "published_auc": published["auc"],
            "published_auc_match": match,
        }
        print(
            f"{label:26s} auc={auc:.4f} ci95=({ci95[0]:.3f}-{ci95[1]:.3f}) "
            f"published={published['auc']:.4f} "
            f"check={'ok' if match else 'MISMATCH'}"
        )

    published_ci = json.loads(STATS_REPORT.read_text(encoding="utf-8"))[
        "hypothesis2"
    ]["test_auc_ci95"]
    script_ci = models[PRIMARY]["ci95"]
    ci_check = {
        "stats_report": _rel(STATS_REPORT),
        "key": "hypothesis2/test_auc_ci95",
        "published_ci95": published_ci,
        "script_ci95": script_ci,
        "agree": bool(published_ci == script_ci),
        "manuscript_prose": "0.546-0.846 (Table 4.3 narrative)",
        "agree_at_3dp": bool(
            [round(v, 3) for v in published_ci] == [round(v, 3) for v in script_ci]
        ),
    }
    print(
        f"published CI {published_ci} vs script CI {script_ci} -> "
        f"{'agree' if ci_check['agree'] else 'DISAGREE'}"
    )

    payload = {
        "tool": "holdout_auc_ci",
        "source": f"{_rel(PREDICTIONS_DIR)}/holdout_*_s42.npz (keys: patient_id, outcome, prob)",
        "method": "95% percentile bootstrap of the patient-level AUC (2.5th and 97.5th percentiles)",
        "resampling": "stratified per class: each draw samples the 34 Poor and 20 Good "
        "holdout patients with replacement; the same method, seed and draw count are "
        "used for all eight arms",
        "bootstrap_implementation": "source/lib/stats.py::bootstrap_auc_ci",
        "confidence_level": 0.95,
        "n_boot": N_BOOT,
        "seed": SEED,
        "degenerate_resample_rule": "an all-one-class draw is redrawn and never counted; "
        "stratified draws always contain both classes, so no redraw was needed "
        "(degenerate_redraws = 0 for every arm)",
        "models": models,
        "published_ci_comparison": {PRIMARY: ci_check},
        "auc_disagreements": disagreements,
    }
    OUTPUT.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    if disagreements:
        print(f"DISAGREEMENTS: {json.dumps(disagreements, indent=2)}")
    else:
        print("all eight AUCs agree with their published holdout reports")
    print(f"wrote {OUTPUT}")
    return 1 if disagreements else 0


if __name__ == "__main__":
    raise SystemExit(main())
