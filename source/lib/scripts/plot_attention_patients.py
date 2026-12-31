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

from paths import PLOTS_DIR, PREDICTIONS_DIR, REPORTS_DIR  # noqa: E402

ATTENTION = REPORTS_DIR / "attention_arms_s42.json"
PREDICTIONS = PREDICTIONS_DIR / "holdout_gat_eeg_ecg_s42.npz"
OUT_DIR = PLOTS_DIR
THRESHOLD = 0.50

CASES = {
    "0754": ("true negative", 0.3959),
    "0829": ("false negative", 0.4119),
    "0632": ("true positive", 0.5413),
    "0678": ("false positive", 0.5569),
}
EXPECTED_OUTCOME = {"0754": 0, "0829": 1, "0632": 1, "0678": 0}


def load_and_check():
    data = json.loads(ATTENTION.read_text())
    arm = data["arms"]["multimodal"]
    names = list(arm["node_names"])
    if len(names) != 20:
        raise SystemExit(f"expected 20 node names, got {len(names)}")

    pred = np.load(PREDICTIONS, allow_pickle=True)
    pid = [str(p) for p in pred["patient_id"]]
    prob = np.asarray(pred["prob"], dtype=float)
    outcome = np.asarray(pred["outcome"], dtype=int)

    matrices = {}
    for patient, (cell, expected) in CASES.items():
        if patient not in pid:
            raise SystemExit(f"patient {patient} missing from predictions")
        i = pid.index(patient)
        stored_prob = float(prob[i])
        if round(stored_prob, 4) != expected:
            raise SystemExit(
                f"patient {patient}: stored probability {stored_prob:.6f} "
                f"does not match {expected:.4f}"
            )
        stored_outcome = int(outcome[i])
        if stored_outcome != EXPECTED_OUTCOME[patient]:
            raise SystemExit(
                f"patient {patient}: stored outcome {stored_outcome} "
                f"does not match {EXPECTED_OUTCOME[patient]}"
            )
        predicted = 1 if stored_prob >= THRESHOLD else 0
        actual_cell = _cell_name(stored_outcome, predicted)
        if actual_cell != cell:
            raise SystemExit(
                f"patient {patient}: cell {actual_cell!r} does not match {cell!r}"
            )

        edge_count = 0
        by_pair = {}
        for edge in arm["edges"]:
            att = edge.get("attention", {})
            if patient not in att:
                raise SystemExit(
                    f"patient {patient}: attention missing for edge {edge['index']}"
                )
            value = float(att[patient])
            if not np.isfinite(value):
                raise SystemExit(
                    f"patient {patient}: non-finite attention on edge {edge['index']}"
                )
            by_pair[(int(edge["src"]), int(edge["dst"]))] = value
            edge_count += 1
        if edge_count == 0:
            raise SystemExit(f"patient {patient}: no attention edges")
        A = np.zeros((len(names), len(names)), dtype=float)
        for (src, dst), value in by_pair.items():
            A[src, dst] = value
        matrices[patient] = A
        print(
            f"check {patient}: {cell}, outcome={stored_outcome}, "
            f"prob={stored_prob:.4f}, edges={edge_count}, "
            f"attention range={A.min():.4f}..{A.max():.4f}"
        )
    return names, matrices


def _cell_name(outcome: int, predicted: int) -> str:
    if outcome == 0 and predicted == 0:
        return "true negative"
    if outcome == 1 and predicted == 0:
        return "false negative"
    if outcome == 1 and predicted == 1:
        return "true positive"
    return "false positive"


def render(names, matrices) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for patient, (cell, expected) in CASES.items():
        A = matrices[patient]
        fig, ax = plt.subplots(figsize=(8.4, 7.2))
        im = ax.imshow(A, cmap="viridis", vmin=0.0, vmax=1.0,
                       interpolation="nearest", origin="upper")
        ax.set_xticks(range(len(names)))
        ax.set_yticks(range(len(names)))
        ax.set_xticklabels(names, rotation=90, fontsize=8)
        ax.set_yticklabels(names, fontsize=8)
        ax.set_xlabel("Destination node")
        ax.set_ylabel("Source node")
        ax.set_title(
            f"Patient {patient}, {cell} (prob = {expected:.4f})\n"
            "Mean per-clip attention, multimodal GAT (seed 42)"
        )
        cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cbar.set_label("Mean per-clip attention")
        fig.tight_layout()
        out = OUT_DIR / f"attention_{patient}_s42.png"
        fig.savefig(out, dpi=150)
        plt.close(fig)
        print(f"wrote {out}")


def main() -> int:
    names, matrices = load_and_check()
    render(names, matrices)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
