
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from paths import HPO_DIR, PLOTS_DIR, REPORTS_DIR  # noqa: E402

HPO_SUMMARY = HPO_DIR / "hpo_summary_late.json"
CV_REPORT = REPORTS_DIR / "cv_gat_eeg_ecg_s42.json"
OUT_PATH = PLOTS_DIR / "learning_curves_folds_s42.png"

CAPTION_MEAN = 0.7064
CAPTION_SD = 0.0738


def main() -> None:
    hpo = json.loads(HPO_SUMMARY.read_text())
    cv = json.loads(CV_REPORT.read_text())

    folds = list(range(1, 11))
    trial_auc = np.array([hpo["folds"][str(f)]["best_auc"] for f in folds], dtype=float)
    refit_auc = np.array([cv["folds"][str(f)]["auc"] for f in folds], dtype=float)
    refit_epoch = np.array([cv["folds"][str(f)]["best_epoch"] for f in folds], dtype=int)

    mean_auc = float(np.mean(trial_auc))
    std_auc = float(np.std(trial_auc))
    if round(mean_auc, 4) != CAPTION_MEAN or round(std_auc, 4) != CAPTION_SD:
        raise SystemExit(
            f"winning-trial AUC mean/SD {mean_auc:.4f}/{std_auc:.4f} "
            f"!= caption {CAPTION_MEAN}/{CAPTION_SD}"
        )
    if not (
        np.isclose(mean_auc, hpo["mean_auc"])
        and np.isclose(std_auc, hpo["std_auc"])
        and np.isclose(mean_auc, cv["selection_mean_auc"])
        and np.isclose(std_auc, cv["selection_std_auc"])
    ):
        raise SystemExit("plotted mean/SD disagree with stored report statistics")

    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(12, 5))

    ax_a.plot(folds, trial_auc, marker="o", color="#1f77b4", label="Winning-trial val AUC")
    ax_a.axhline(mean_auc, color="#1f77b4", linestyle="--", linewidth=1,
                 label=f"Mean {mean_auc:.4f}")
    ax_a.fill_between(
        [min(folds), max(folds)],
        mean_auc - std_auc,
        mean_auc + std_auc,
        color="#1f77b4",
        alpha=0.15,
        label=f"Mean ± SD ({std_auc:.4f})",
    )
    ax_a.set_title("A. Winning-trial validation AUC per fold")
    ax_a.set_xlabel("Fold")
    ax_a.set_ylabel("Validation AUC")
    ax_a.set_xticks(folds)
    ax_a.set_ylim(0.5, 1.0)
    ax_a.grid(alpha=0.3)
    ax_a.legend(loc="lower left", fontsize=8)

    ax_b.bar(folds, refit_auc, color="#ff7f0e", alpha=0.6, label="Refit val AUC")
    ax_b.set_xlabel("Fold")
    ax_b.set_ylabel("Refit validation AUC")
    ax_b.set_xticks(folds)
    ax_b.set_ylim(0.5, 1.0)
    ax_b.grid(alpha=0.3)

    ax_b2 = ax_b.twinx()
    ax_b2.plot(folds, refit_epoch, marker="D", color="#2ca02c", label="Best epoch")
    ax_b2.set_ylabel("Refit best epoch")
    ax_b2.set_ylim(0, max(refit_epoch) + 5)

    ax_b.set_title("B. Refit best epoch and validation AUC per fold")
    handles_b, labels_b = ax_b.get_legend_handles_labels()
    handles_b2, labels_b2 = ax_b2.get_legend_handles_labels()
    ax_b.legend(handles_b + handles_b2, labels_b + labels_b2, loc="upper right", fontsize=8)

    fig.suptitle(
        "Learning curves of the ten development-pool folds "
        f"(winning-trial AUC mean {mean_auc:.4f}, SD {std_auc:.4f})"
    )
    fig.tight_layout()
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PATH, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(
        f"wrote {OUT_PATH} | winning-trial mean {mean_auc:.4f}, SD {std_auc:.4f} "
        f"(matched caption {CAPTION_MEAN}/{CAPTION_SD})"
    )


if __name__ == "__main__":
    main()
