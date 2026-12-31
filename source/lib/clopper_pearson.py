
import json

from scipy.stats import beta

from paths import REPORTS_DIR, display_path

ALPHA = 0.05
SOURCE = REPORTS_DIR / "eval_gat_eeg_ecg_s42.json"
OUTPUT = REPORTS_DIR / "clopper_pearson_s42.json"
OPERATING_POINTS = ("op_0", "op_3", "op_5")
KNOWN = {
    (0, 20): (0.0, 0.168433),
    (1, 20): (0.001265, 0.248733),
    (5, 34): (0.049528, 0.310566),
    (1, 81): (0.000313, 0.066876),
}


def interval(hits, trials, alpha=ALPHA):
    if trials <= 0:
        raise ValueError("trials must be positive")
    if not 0 <= hits <= trials:
        raise ValueError("hits must lie in [0, trials]")
    low = 0.0 if hits == 0 else float(beta.ppf(alpha / 2, hits, trials - hits + 1))
    high = 1.0 if hits == trials else float(beta.ppf(1 - alpha / 2, hits + 1, trials - hits))
    return low, high


def metric(hits, trials):
    low, high = interval(hits, trials)
    return {
        "numerator": hits,
        "denominator": trials,
        "point_estimate": hits / trials if trials else None,
        "point_estimate_pct": round(hits / trials * 100, 2) if trials else None,
        "ci95": [low, high],
        "ci95_pct": [round(low * 100, 2), round(high * 100, 2)],
    }


def self_check():
    for (hits, trials), (want_low, want_high) in KNOWN.items():
        low, high = interval(hits, trials)
        assert abs(low - want_low) < 1e-6, (hits, trials, low, want_low)
        assert abs(high - want_high) < 1e-6, (hits, trials, high, want_high)
    assert interval(0, 20)[0] == 0.0
    assert interval(20, 20)[1] == 1.0


def build(source):
    clinical = source["clinical"]
    result = {
        "source": display_path(SOURCE),
        "method": "clopper-pearson",
        "interval_definition": "beta-quantile (scipy.stats.beta)",
        "confidence_level": 1 - ALPHA,
        "alpha": ALPHA,
        "operating_points": {},
    }
    for name in OPERATING_POINTS:
        op = clinical[name]
        entry = {"threshold": op["threshold"], "target_fpr": op.get("target_fpr")}
        for block in ("val", "test"):
            counts = op[block]
            entry[block] = {
                "counts": {k: counts[k] for k in ("tp", "fp", "tn", "fn")},
                "false_positive_rate": metric(counts["fp"], counts["n_negative"]),
                "sensitivity": metric(counts["tp"], counts["n_positive"]),
            }
        result["operating_points"][name] = entry
    return result


def main():
    self_check()
    source = json.loads(SOURCE.read_text())
    result = build(source)
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(f"wrote {display_path(OUTPUT)}")


if __name__ == "__main__":
    main()
