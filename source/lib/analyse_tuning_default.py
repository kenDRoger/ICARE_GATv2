"""Did hyperparameter optimization improve the GAT? Paired test, frozen default.

Primary test: paired Wilcoxon signed-rank over the 25 repeat-fold AUCs of the
optimized and default arms (same 5x5 plan, same seed, so the folds are paired).
Secondary: DeLong on the 54-patient holdout, added to the Holm family of
pairwise holdout comparisons recomputed from the prediction files.

Run after source/lib/train_default_gat.py --repeated-cv has finished:
    .venv/bin/python source/lib/analyse_tuning_default.py --seed 42
"""
from __future__ import annotations

import argparse
import glob
import json
import sys
from pathlib import Path

import numpy as np

SRC = Path(__file__).resolve().parent
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from paths import PREDICTIONS_DIR, REPORTS_DIR, ensure_dirs  # noqa: E402
from stats import delong_test, holm_pvalues  # noqa: E402


def load_npz(path: Path):
    data = np.load(path)
    return (
        np.asarray(data["patient_id"], dtype=str),
        np.asarray(data["outcome"], dtype=int),
        np.asarray(data["prob"], dtype=float),
    )


def load_fold_aucs(path: Path) -> list[float]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    return [float(v) for v in payload["fold_aucs"]]


def holdout_family(seed: int, tuning_p: float):
    stats_path = REPORTS_DIR / f"stats_gat_eeg_ecg_s{seed}.json"
    if not stats_path.exists():
        return None
    planned = json.loads(stats_path.read_text(encoding="utf-8"))["hypothesis1"]["pairs"]
    allowed = {"gat:ecg", "gat:eeg", "resnet:eeg_ecg", "rf:eeg_ecg"}
    rows = [(p["dataset"], p["sibling"], float(p["delong_p"]))
            for p in planned if p["sibling"] in allowed]
    rows.append(("test", "default-vs-selected", float(tuning_p)))
    adjusted = holm_pvalues([r[2] for r in rows])
    return {
        "n_tests": len(rows),
        "family": "four comparators on both evaluation settings, plus the tuning test",
        "comparisons": [
            {"dataset": ds, "comparison": sib, "p_raw": raw, "p_holm": float(adj)}
            for (ds, sib, raw), adj in zip(rows, adjusted)
        ],
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    ensure_dirs()

    default_cv = REPORTS_DIR / f"repeated_cv_default_s{args.seed}.json"
    optimized_cv = REPORTS_DIR / f"repeated_cv_s{args.seed}.json"
    for path in (default_cv, optimized_cv):
        if not path.exists():
            raise FileNotFoundError(f"missing {path}")

    default_aucs = load_fold_aucs(default_cv)
    optimized_aucs = load_fold_aucs(optimized_cv)
    if len(default_aucs) != len(optimized_aucs):
        raise RuntimeError(
            f"unpaired fold counts: default {len(default_aucs)}, "
            f"optimized {len(optimized_aucs)}"
        )

    from scipy.stats import wilcoxon

    differences = np.asarray(optimized_aucs) - np.asarray(default_aucs)
    try:
        w = wilcoxon(optimized_aucs, default_aucs, zero_method="wilcox", alternative="two-sided")
        wilcoxon_p = float(w.pvalue)
    except ValueError as exc:
        wilcoxon_p = float("nan")
        print(f"wilcoxon unavailable: {exc}")

    ids_def, y_def, p_def = load_npz(PREDICTIONS_DIR / f"holdout_default_gat_eeg_ecg_s{args.seed}.npz")
    ids_opt, y_opt, p_opt = load_npz(PREDICTIONS_DIR / f"holdout_gat_eeg_ecg_s{args.seed}.npz")
    if not np.array_equal(ids_def, ids_opt):
        raise RuntimeError("holdout patient sets differ between the two arms")
    if not np.array_equal(y_def, y_opt):
        raise RuntimeError("holdout labels differ between the two arms")
    holdout_test = delong_test(y_opt, p_opt, p_def)

    payload = {
        "seed": args.seed,
        "question": "does hyperparameter optimization improve the GAT",
        "primary_test": "paired Wilcoxon signed-rank over repeat-fold AUCs",
        "n_pairs": len(default_aucs),
        "default_mean": float(np.mean(default_aucs)),
        "optimized_mean": float(np.mean(optimized_aucs)),
        "mean_difference_optimized_minus_default": float(np.mean(differences)),
        "median_difference": float(np.median(differences)),
        "wilcoxon_p": wilcoxon_p,
        "holdout": {
            "n_patients": int(len(y_opt)),
            "optimized_auc": float(holdout_test["auc1"]),
            "default_auc": float(holdout_test["auc2"]),
            "difference_optimized_minus_default": float(
                holdout_test["auc1"] - holdout_test["auc2"]
            ),
            "delong_p": float(holdout_test["p_two_sided"]),
        },
        "holm_family": holdout_family(args.seed, holdout_test["p_two_sided"]),
    }
    out = REPORTS_DIR / f"tuning_default_s{args.seed}.json"
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print(f"repeat folds           : {payload['n_pairs']}")
    print(f"default mean AUC       : {payload['default_mean']:.4f}")
    print(f"optimized mean AUC     : {payload['optimized_mean']:.4f}")
    print(f"mean difference        : {payload['mean_difference_optimized_minus_default']:+.4f}")
    print(f"Wilcoxon p             : {payload['wilcoxon_p']:.4f}")
    print(f"holdout default        : {payload['holdout']['default_auc']:.4f}")
    print(f"holdout optimized      : {payload['holdout']['optimized_auc']:.4f}")
    print(f"DeLong p (holdout)     : {payload['holdout']['delong_p']:.4f}")
    family = payload["holm_family"]
    if family:
        print(f"Holm family            : {family['n_tests']} planned tests")
        for c in family["comparisons"]:
            if c["p_holm"] < 1.0:
                print(f"  {c['dataset']:5s} {c['comparison']:22s} raw {c['p_raw']:.4f} -> holm {c['p_holm']:.4f}")
    print(f"written: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
