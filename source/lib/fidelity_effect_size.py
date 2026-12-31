
import json

from paths import REPORTS_DIR, display_path

SOURCE = REPORTS_DIR / "interpret_gat_eeg_ecg_s42.json"
OUTPUT = REPORTS_DIR / "fidelity_effect_size_s42.json"
OUTCOME_THRESHOLD = 0.50


def rank_biserial_magnitude(statistic, n):
    total = n * (n + 1) / 2.0
    return 1.0 - 2.0 * statistic / total, total


def wilcoxon_block(block, n_key):
    n = int(block[n_key])
    statistic = float(block["statistic"])
    r_mag, total = rank_biserial_magnitude(statistic, n)
    return {
        "n": n,
        "statistic": statistic,
        "p_value": float(block["p_value"]),
        "statistic_definition": (
            "smaller of the two rank sums (scipy two-sided Wilcoxon)"),
        "rank_sum_total": total,
        "rank_biserial_magnitude": round(r_mag, 6),
        "rank_biserial_signed": None,
        "signed_value_reason": (
            "the artifact stores the smaller rank sum, not which of the "
            "paired differences it ranks, so the direction of the effect "
            "cannot be recovered from the stored data"),
    }


def main():
    report = json.loads(SOURCE.read_text())
    fidelity = report["fidelity"]

    budgets = []
    for b in fidelity["per_budget"]:
        gap = b["delta_auc_top"] - b["delta_auc_rand"]
        budgets.append({
            "k": int(b["k"]),
            "delta_auc_top": round(b["delta_auc_top"], 6),
            "delta_auc_rand": round(b["delta_auc_rand"], 6),
            "gap_auc_top_minus_rand": round(gap, 6),
        })
    largest = max(budgets, key=lambda b: b["gap_auc_top_minus_rand"])
    k_ref = int(fidelity["k_ref"])
    reference = next(b for b in budgets if b["k"] == k_ref)

    artifact = {
        "tool": "fidelity_effect_size",
        "source": display_path(SOURCE),
        "seed": int(report["seed"]),
        "sign_convention": (
            "r_rb = (W+ - W-) / (W+ + W-) for the paired differences "
            "|dP|_top - |dP|_rand; positive means top-attention removal "
            "changes the predicted probability more than random removal"),
        "patient_wilcoxon": wilcoxon_block(
            fidelity["wilcoxon_patient"], "n_patients"),
        "budget_wilcoxon": wilcoxon_block(
            fidelity["wilcoxon_budget"], "n"),
        "probability_difference": {
            "available": False,
            "per_budget": None,
            "overall": None,
            "reason": (
                "the stored fidelity block keeps AUC deltas per budget, not "
                "the per-patient |dP| pairs the mean and median would need; "
                "computing them requires re-running the ablation"),
        },
        "reclassification": {
            "available": False,
            "reference_budget": k_ref,
            "n_patients": int(report["n_patients"]),
            "threshold": OUTCOME_THRESHOLD,
            "count": None,
            "percent": None,
            "reason": (
                "the ablated per-patient probabilities at the reference "
                "budget were not saved, so no predicted class under "
                "top-attention removal can be compared with the intact one"),
        },
        "divergence_gap": {
            "reference_budget": k_ref,
            "reference_gap_auc": reference["gap_auc_top_minus_rand"],
            "largest_gap_budget": largest["k"],
            "largest_gap_auc": largest["gap_auc_top_minus_rand"],
            "per_budget": budgets,
            "note": (
                "k_ref is the middle of the seven-budget grid, not the budget "
                "of largest divergence"),
        },
    }

    assert 0.0 <= artifact["patient_wilcoxon"]["rank_biserial_magnitude"] <= 1.0
    assert 0.0 <= artifact["budget_wilcoxon"]["rank_biserial_magnitude"] <= 1.0
    assert largest["gap_auc_top_minus_rand"] >= reference["gap_auc_top_minus_rand"]

    OUTPUT.write_text(json.dumps(artifact, indent=2) + "\n")
    print(json.dumps({k: artifact[k] for k in (
        "patient_wilcoxon", "budget_wilcoxon", "divergence_gap")}, indent=2))


if __name__ == "__main__":
    main()
