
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

from paths import PLOTS_DIR, REPORTS_DIR  # noqa: E402

HISTORY = REPORTS_DIR / "validation_loss_folds_s42.json"
CV_REPORT = REPORTS_DIR / "cv_gat_eeg_ecg_s42.json"
OUT_PATH = PLOTS_DIR / "validation_loss_folds_s42.png"


def main() -> None:
    report = json.loads(HISTORY.read_text())
    cv = json.loads(CV_REPORT.read_text())

    if not report.get("guard_all_passed") or not report.get("all_best_epochs_matched"):
        raise SystemExit("reproduction guard did not pass for every fold")

    folds = list(range(1, 11))
    fig, axes = plt.subplots(2, 5, figsize=(17.5, 6.6), sharex=False)
    for ax, f in zip(axes.ravel(), folds):
        rec = report["folds"][str(f)]
        stored_auc = cv["folds"][str(f)]["auc"]
        if abs(rec["guard"]["stored_auc"] - stored_auc) > 1e-9:
            raise SystemExit(f"fold {f}: artifact guard AUC differs from stored CV report")
        if rec["best_epoch"] != rec["stored_best_epoch"]:
            raise SystemExit(f"fold {f}: best epoch mismatch")

        epochs = np.array(rec["epoch"], dtype=int)
        ax.plot(epochs, rec["train_loss"], color="#1f77b4", lw=1.6, label="Training loss")
        ax.plot(epochs, rec["val_loss"], color="#d62728", lw=1.6, label="Validation loss")
        ax.axvline(rec["best_epoch"], color="0.35", ls="--", lw=1.0)
        ax.set_title(f"Fold {f}  (best epoch {rec['best_epoch']}, AUC {stored_auc:.4f})", fontsize=9)
        ax.tick_params(labelsize=8)
        ax.grid(alpha=0.25)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.950), ncol=2, frameon=False, fontsize=10)
    fig.supxlabel("Epoch", fontsize=10)
    fig.supylabel("Cross-entropy loss", fontsize=10)
    fig.suptitle(
        "Training and validation loss, ten development folds, selected multimodal GAT",
        fontsize=11, y=0.985,
    )
    fig.tight_layout(rect=(0.01, 0.02, 1, 0.90))
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PATH, dpi=160)
    plt.close(fig)
    print(f"wrote {OUT_PATH} ({OUT_PATH.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
