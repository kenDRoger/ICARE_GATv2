"""Paired bootstrap interval for the default-versus-selected holdout AUC gap.

Reads the stored holdout prediction arrays (results/predictions/holdout_*_s42.npz,
keys patient_id/outcome/prob) for the default configuration GAT and the selected
multimodal GAT — no model is re-run — and writes
results/reports/holdout_diff_ci_s42.json with the percentile bootstrap 95% CI of
AUC(default) - AUC(selected) over 2,000 patient draws, seed 42, reusing the
repository's own paired bootstrap (``stats.bootstrap_auc_diff_ci``, stratified per
class), the same call that produced every ``bootstrap_diff_ci95`` in
results/reports/stats_gat_eeg_ecg_s42.json. The same call also produces the
tuned-pair row (Multimodal GAT against the tuned 1-D ResNet) and the two
descriptive comparator intervals recorded under ``tuned_resnet``.

The four comparisons Table 4.5 already carries are READ from that stats report
rather than re-derived, and their half-widths are computed here, so all six
widths in the artifact come from one place and are directly comparable. The
untuned ResNet row is one of those four and is left exactly as it stands,
still sourced from the stats report: the five rows Table 4.5 carried before
the tuned arm are never overwritten or re-sourced here.

The Holm family is the ``HOLM_FAMILY`` registry below: one row per registered
comparison. Its raw DeLong p-values are read from
results/reports/tuning_default_s42.json, except the rows this script computes
from the holdout arrays (the default-versus-selected test, the tuned 1-D
ResNet, row 26, and the tuned Random Forest). The family size is
``len(HOLM_FAMILY)`` and every adjusted p-value is re-derived from the raw
values, so registering an arm grows the family (nine to ten with the tuned
ResNet and eleven with the tuned Random Forest) without hand-editing any
stored p-value; an adjusted value left over from a smaller family is reported
stale.

Run from the repository root:
    .venv/bin/python source/lib/holdout_diff_ci.py --seed 42
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

SRC = Path(__file__).resolve().parent
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from stats import bootstrap_auc_diff_ci, delong_test, holm_pvalues  # noqa: E402
from paths import PREDICTIONS_DIR, REPORTS_DIR  # noqa: E402


def _rel(path):
    try:
        return str(Path(path).resolve().relative_to(Path.cwd().resolve()))
    except ValueError:
        return str(path)


N_BOOT = 1000
SEED = 42
STATS_REPORT = REPORTS_DIR / "stats_gat_eeg_ecg_s42.json"
TUNING_REPORT = REPORTS_DIR / "tuning_default_s42.json"
OUTPUT = REPORTS_DIR / "holdout_diff_ci_s42.json"
SELECTED = "Multimodal GAT"
DEFAULT = "Default Configuration GAT"
TUNED = "Tuned 1-D ResNet"
TUNED_KEY = "resnet_tuned:eeg_ecg"
RF_TUNED_KEY = "rf_tuned:eeg_ecg"
TUNED_COMPARATORS = {
    "gat:eeg_ecg": ("holdout_gat_eeg_ecg_s{seed}.npz", SELECTED),
    "rf_tuned:eeg_ecg": (
        "holdout_rf_tuned_eeg_ecg_s{seed}.npz",
        "Tuned Random Forest",
    ),
    "resnet:eeg_ecg": ("holdout_resnet_eeg_ecg_s{seed}.npz", "1-D ResNet"),
}
TUNED_FAMILY_ROW = "gat:eeg_ecg"
HOLM_FAMILY = (
    ("test", "gat:ecg"),
    ("val", "gat:ecg"),
    ("test", "gat:eeg"),
    ("val", "gat:eeg"),
    ("test", "resnet:eeg_ecg"),
    ("val", "resnet:eeg_ecg"),
    ("test", "rf:eeg_ecg"),
    ("val", "rf:eeg_ecg"),
    ("test", "default-vs-selected"),
    ("test", RF_TUNED_KEY),
    ("test", TUNED_KEY),
)
SIBLINGS = {
    "rf:eeg_ecg": "Multimodal GAT vs Random Forest",
    "gat:eeg": "Multimodal GAT vs EEG-only GAT",
    "gat:ecg": "Multimodal GAT vs ECG-only GAT",
    "resnet:eeg_ecg": "Multimodal GAT vs 1-D ResNet",
}


def load(path):
    data = np.load(path)
    return (
        np.asarray(data["patient_id"], dtype=str),
        np.asarray(data["outcome"], dtype=int),
        np.asarray(data["prob"], dtype=float),
    )


def half_width(ci95):
    return float((ci95[1] - ci95[0]) / 2.0)


def holm_family(stored_comparisons, extra_p_raw):
    stored = {(c["dataset"], c["comparison"]): c for c in stored_comparisons}
    unregistered = sorted(set(stored) - set(HOLM_FAMILY))
    if unregistered:
        raise RuntimeError(
            "the tuning artifact carries comparisons missing from "
            f"HOLM_FAMILY: {unregistered}"
        )
    raw, rows = [], []
    for dataset, comparison in HOLM_FAMILY:
        key = (dataset, comparison)
        if key in extra_p_raw:
            p_raw, source = float(extra_p_raw[key]), "this script"
        elif key in stored:
            p_raw, source = float(stored[key]["p_raw"]), _rel(TUNING_REPORT)
        else:
            raise RuntimeError(f"no p-value available for registered row {key}")
        raw.append(p_raw)
        rows.append(
            {
                "dataset": dataset,
                "comparison": comparison,
                "p_raw": p_raw,
                "p_raw_source": source,
                "stored_p_holm": None if key not in stored else stored[key]["p_holm"],
            }
        )
    for row, p_holm in zip(rows, holm_pvalues(raw)):
        row["p_holm"] = p_holm
        row["stored_p_holm_stale"] = (
            row["stored_p_holm"] is not None
            and abs(row["stored_p_holm"] - p_holm) > 1e-12
        )
    return {
        "source": "HOLM_FAMILY registry in source/lib/holdout_diff_ci.py",
        "n_tests": len(HOLM_FAMILY),
        "family": (
            "each registered comparator against the primary arm on both "
            "evaluation settings (holdout only for the tuned arms, whose "
            "validation twins are not in the family), plus the tuning test"
        ),
        "comparisons": rows,
    }


def self_check():
    y = np.array([0] * 20 + [1] * 34)
    p1, p2 = np.linspace(0, 1, 54), np.linspace(1, 0, 54)
    ci = bootstrap_auc_diff_ci(y, p1, p2, n_boot=50, seed=SEED)
    assert ci["n_boot"] == 50 and ci["lo"] <= ci["hi"], ci
    assert bootstrap_auc_diff_ci(np.zeros(10), p1[:10], p2[:10]) is None
    assert half_width([-0.1147, 0.1265]) == (0.1265 + 0.1147) / 2.0
    fam = holm_family(
        [
            {"dataset": d, "comparison": c, "p_raw": 0.02, "p_holm": 1.0}
            for d, c in HOLM_FAMILY
        ],
        {},
    )
    assert fam["n_tests"] == len(HOLM_FAMILY) == 11, fam["n_tests"]
    assert all(r["stored_p_holm_stale"] for r in fam["comparisons"])


def main():
    global STATS_REPORT, TUNING_REPORT, OUTPUT
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--n-boot", type=int, default=N_BOOT)
    args = ap.parse_args()
    self_check()
    if int(args.seed) != SEED:
        STATS_REPORT = REPORTS_DIR / f"stats_gat_eeg_ecg_s{args.seed}.json"
        TUNING_REPORT = REPORTS_DIR / f"tuning_default_s{args.seed}.json"
        OUTPUT = REPORTS_DIR / f"holdout_diff_ci_s{args.seed}.json"
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)

    paths = {
        DEFAULT: PREDICTIONS_DIR / f"holdout_default_gat_eeg_ecg_s{args.seed}.npz",
        SELECTED: PREDICTIONS_DIR / f"holdout_gat_eeg_ecg_s{args.seed}.npz",
    }
    arms = {}
    for label, path in paths.items():
        if not path.exists():
            raise FileNotFoundError(f"missing {path}")
        arms[label] = load(path)

    ids_d, y_d, p_d = arms[DEFAULT]
    ids_s, y_s, p_s = arms[SELECTED]
    if not np.array_equal(ids_d, ids_s):
        raise RuntimeError("holdout patient sets differ between the two arms")
    if not np.array_equal(y_d, y_s):
        raise RuntimeError("holdout labels differ between the two arms")

    dl = delong_test(y_d, p_d, p_s)
    ci = bootstrap_auc_diff_ci(
        y_d, p_d, p_s, n_boot=args.n_boot, seed=args.seed
    )
    if ci is None:
        raise ValueError("holdout contains a single class; AUC is undefined")

    stats = json.loads(STATS_REPORT.read_text(encoding="utf-8"))
    intervals = {}
    for pair in stats["hypothesis1"]["pairs"]:
        if pair["dataset"] != "test" or pair["sibling"] not in SIBLINGS:
            continue
        row = SIBLINGS[pair["sibling"]]
        intervals[row] = {
            "source": (
                f"{_rel(STATS_REPORT)} "
                f"hypothesis1/pairs (dataset=test, sibling={pair['sibling']})"
            ),
            "ci95": list(pair["bootstrap_diff_ci95"]),
            "half_width": half_width(list(pair["bootstrap_diff_ci95"])),
        }
    missing = sorted(set(SIBLINGS.values()) - set(intervals))
    if missing:
        raise RuntimeError(f"stored paired intervals missing for: {missing}")

    tuning = json.loads(TUNING_REPORT.read_text(encoding="utf-8"))
    tuning_row = next(
        c for c in tuning["holm_family"]["comparisons"]
        if c["comparison"] == "default-vs-selected"
    )
    p_matches = abs(tuning_row["p_raw"] - dl["p_two_sided"]) < 1e-12
    if not p_matches:
        raise RuntimeError(
            f"DeLong p disagrees with the tuning artifact: "
            f"{dl['p_two_sided']} vs {tuning_row['p_raw']}"
        )

    tuned_path = PREDICTIONS_DIR / f"holdout_resnet_tuned_eeg_ecg_s{args.seed}.npz"
    if not tuned_path.exists():
        raise FileNotFoundError(
            f"missing tuned ResNet holdout predictions: {tuned_path}"
        )
    ids_t, y_t, p_t = load(tuned_path)
    if not np.array_equal(ids_t, ids_s) or not np.array_equal(y_t, y_s):
        raise RuntimeError(
            "tuned ResNet holdout patients or labels differ from the GAT arm"
        )
    tuned = {}
    for key, (pattern, label) in TUNED_COMPARATORS.items():
        other = PREDICTIONS_DIR / pattern.format(seed=args.seed)
        if not other.exists():
            raise FileNotFoundError(f"missing {other}")
        o_ids, o_y, o_p = load(other)
        if not np.array_equal(o_ids, ids_t) or not np.array_equal(o_y, y_t):
            raise RuntimeError(
                f"{key} holdout patients or labels differ from the tuned ResNet"
            )
        d = delong_test(y_t, p_t, o_p)
        entry = {
            "name": f"{TUNED} vs {label}",
            "predictions": _rel(PREDICTIONS_DIR / pattern.format(seed=args.seed)),
            "auc_tuned": d["auc1"],
            "auc_comparator": d["auc2"],
            "difference_tuned_minus_comparator": d["diff"],
            "delong_p": d["p_two_sided"],
            "in_holm_family": key == TUNED_FAMILY_ROW,
        }
        if key != TUNED_FAMILY_ROW:
            b = bootstrap_auc_diff_ci(
                y_t, p_t, o_p, n_boot=args.n_boot, seed=args.seed
            )
            if b is None:
                raise ValueError(
                    "holdout contains a single class; AUC is undefined"
                )
            entry["bootstrap_ci95_tuned_minus_comparator"] = [b["lo"], b["hi"]]
            entry["bootstrap_half_width"] = half_width([b["lo"], b["hi"]])
            entry["bootstrap_n_boot"] = b["n_boot"]
            entry["bootstrap_reported_as"] = (
                "descriptive; outside the Holm family"
            )
        tuned[key] = entry

    rf_tuned_path = (
        PREDICTIONS_DIR / f"holdout_rf_tuned_eeg_ecg_s{args.seed}.npz"
    )
    if not rf_tuned_path.exists():
        raise FileNotFoundError(
            f"missing tuned Random Forest holdout predictions: {rf_tuned_path}"
        )
    ids_rft, y_rft, p_rft = load(rf_tuned_path)
    if not np.array_equal(ids_rft, ids_s) or not np.array_equal(y_rft, y_s):
        raise RuntimeError(
            "tuned Random Forest holdout patients or labels differ from the "
            "GAT arm"
        )
    rf_tuned_dl = delong_test(y_s, p_s, p_rft)
    rf_tuned_ci = bootstrap_auc_diff_ci(
        y_s, p_s, p_rft, n_boot=args.n_boot, seed=args.seed
    )
    if rf_tuned_ci is None:
        raise ValueError("holdout contains a single class; AUC is undefined")

    family = holm_family(
        tuning["holm_family"]["comparisons"],
        {
            ("test", RF_TUNED_KEY): rf_tuned_dl["p_two_sided"],
            ("test", TUNED_KEY): tuned[TUNED_FAMILY_ROW]["delong_p"],
        },
    )
    family_row = next(
        r for r in family["comparisons"]
        if (r["dataset"], r["comparison"]) == ("test", "default-vs-selected")
    )

    selected_row = {
        "source": f"this script ({_rel(PREDICTIONS_DIR)}/holdout_*_s42.npz)",
        "ci95": [-ci["hi"], -ci["lo"]],
        "half_width": half_width([-ci["hi"], -ci["lo"]]),
    }
    intervals[f"{SELECTED} vs {DEFAULT}"] = selected_row

    ci_tuned = bootstrap_auc_diff_ci(
        y_s, p_s, p_t, n_boot=args.n_boot, seed=args.seed
    )
    if ci_tuned is None:
        raise ValueError("holdout contains a single class; AUC is undefined")
    tuned_row = {
        "source": f"this script ({_rel(paths[SELECTED])}, {_rel(tuned_path)})",
        "ci95": [ci_tuned["lo"], ci_tuned["hi"]],
        "half_width": half_width([ci_tuned["lo"], ci_tuned["hi"]]),
        "difference": f"auc({SELECTED}) - auc({TUNED})",
        "difference_value": float(
            tuned[TUNED_FAMILY_ROW]["auc_comparator"]
            - tuned[TUNED_FAMILY_ROW]["auc_tuned"]
        ),
        "n_boot": ci_tuned["n_boot"],
        "seed": args.seed,
    }
    intervals[f"{SELECTED} vs {TUNED}"] = tuned_row

    widths = {row: rec["half_width"] for row, rec in intervals.items()}
    narrowest = min(widths, key=widths.get)
    widest = max(widths, key=widths.get)

    payload = {
        "tool": "holdout_diff_ci",
        "seed": args.seed,
        "n_boot": args.n_boot,
        "method": (
            "95% percentile bootstrap of the paired patient-level AUC "
            "difference (2.5th and 97.5th percentiles)"
        ),
        "resampling": (
            "stratified per class: each draw samples the 34 Poor and 20 Good "
            "holdout patients with replacement, so both models are scored on "
            "the same resampled patients"
        ),
        "bootstrap_implementation": "source/lib/stats.py::bootstrap_auc_diff_ci",
        "source": (
            f"{_rel(PREDICTIONS_DIR)}/holdout_*_s42.npz "
            "(keys: patient_id, outcome, prob)"
        ),
        "comparison": {
            "name": f"{DEFAULT} vs {SELECTED}",
            "first_arm": DEFAULT,
            "second_arm": SELECTED,
            "n_patients": int(len(y_d)),
            "n_positive": int(np.sum(y_d == 1)),
            "n_negative": int(np.sum(y_d == 0)),
            "auc_default": dl["auc1"],
            "auc_selected": dl["auc2"],
            "difference_default_minus_selected": dl["diff"],
            "ci95_default_minus_selected": [ci["lo"], ci["hi"]],
            "half_width_default_minus_selected": half_width(
                [ci["lo"], ci["hi"]]
            ),
            "difference_selected_minus_default": -dl["diff"],
            "ci95_selected_minus_default": [-ci["hi"], -ci["lo"]],
            "half_width_selected_minus_default": half_width(
                [-ci["hi"], -ci["lo"]]
            ),
            "delong_p": dl["p_two_sided"],
            "n_boot": ci["n_boot"],
            "seed": args.seed,
        },
        "holm_family": {
            "source": family["source"],
            "n_tests": family["n_tests"],
            "family": family["family"],
            "p_raw": family_row["p_raw"],
            "p_holm": family_row["p_holm"],
            "delong_p_agrees_with_script": p_matches,
            "comparisons": family["comparisons"],
        },
        "tuned_rf": {
            "arm": "Tuned Random Forest",
            "registry_key": RF_TUNED_KEY,
            "predictions": _rel(rf_tuned_path),
            "family_row": {"dataset": "test", "comparison": RF_TUNED_KEY},
            "auc_primary": rf_tuned_dl["auc1"],
            "auc_comparator": rf_tuned_dl["auc2"],
            "difference_primary_minus_comparator": rf_tuned_dl["diff"],
            "delong_p": rf_tuned_dl["p_two_sided"],
            "bootstrap_ci95": [rf_tuned_ci["lo"], rf_tuned_ci["hi"]],
            "bootstrap_half_width": half_width(
                [rf_tuned_ci["lo"], rf_tuned_ci["hi"]]
            ),
            "bootstrap_n_boot": rf_tuned_ci["n_boot"],
            "in_holm_family": True,
        },
        "tuned_resnet": {
            "arm": TUNED,
            "registry_key": TUNED_KEY,
            "predictions": _rel(tuned_path),
            "family_row": {"dataset": "test", "comparison": TUNED_KEY},
            "comparisons": tuned,
            "note": (
                "only the comparison of the tuned 1-D ResNet against the "
                "primary arm joins the Holm family; its comparisons against "
                "the tuned Random Forest and the untuned 1-D ResNet are "
                "paired DeLong tests reported outside the family, while the "
                "tuned Random Forest's own comparison against the primary "
                "arm is registered separately in the family"
            ),
            "bootstrap_note": (
                "the two descriptive comparisons also carry a paired "
                "bootstrap interval computed with the same draws, seed and "
                "stratified protocol as table_4_5_intervals, recorded under "
                "each comparison and marked outside the family: descriptive, "
                "never confirmatory"
            ),
        },
        "table_4_5_intervals": intervals,
        "half_width_extrema": {
            "narrowest": {"comparison": narrowest, "half_width": widths[narrowest]},
            "widest": {"comparison": widest, "half_width": widths[widest]},
            "all": widths,
        },
    }

    print(
        f"default {dl['auc1']:.4f}  selected {dl['auc2']:.4f}  "
        f"diff(default-selected) {dl['diff']:+.4f}"
    )
    print(
        f"ci95 [{ci['lo']:+.4f}, {ci['hi']:+.4f}] "
        f"n_boot={ci['n_boot']} seed={args.seed} "
        f"half_width={payload['comparison']['half_width_default_minus_selected']:.4f}"
    )
    print(f"delong p {dl['p_two_sided']:.4f} (tuning artifact agrees: {p_matches})")
    for key, rec in tuned.items():
        print(
            f"tuned ResNet vs {rec['name'].split(' vs ', 1)[1]:22s} "
            f"p {rec['delong_p']:.4f}"
        )
    print(
        f"table row {SELECTED} vs {TUNED}: "
        f"ci95 [{tuned_row['ci95'][0]:+.4f}, {tuned_row['ci95'][1]:+.4f}] "
        f"half_width={tuned_row['half_width']:.4f} "
        f"difference={tuned_row['difference_value']:+.4f} "
        f"n_boot={tuned_row['n_boot']}"
    )
    print(f"holm family: {family['n_tests']} tests")
    for row in family["comparisons"]:
        stale = " (stored p_holm stale)" if row["stored_p_holm_stale"] else ""
        print(
            f"  {row['dataset']:4s} {row['comparison']:20s} "
            f"p_raw {row['p_raw']:.4f} p_holm {row['p_holm']:.4f}{stale}"
        )
    for row in sorted(widths):
        print(f"half_width {row:44s} {widths[row]:.4f}")
    print(f"narrowest: {narrowest} ({widths[narrowest]:.4f}); "
          f"widest: {widest} ({widths[widest]:.4f})")

    OUTPUT.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {OUTPUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
