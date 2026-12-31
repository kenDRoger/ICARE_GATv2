
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[3]
LIB = Path(__file__).resolve().parents[1]
if str(LIB) not in sys.path:
    sys.path.insert(0, str(LIB))

import features.parquet_loader as pl  # noqa: E402
import train as train_module  # noqa: E402
from cv import build_plan, load_patient_outcomes  # noqa: E402
from features.node_features import build_training_nfm  # noqa: E402
from graph.fold_graphs import (  # noqa: E402
    DEFAULT_TOPOLOGY,
    build_fold_graphs,
    plan_patients,
    precompute_plan_te,
)
from hpo import config_from_params  # noqa: E402
from models.gat import GATv2Model  # noqa: E402
from paths import REPORTS_DIR  # noqa: E402
from train import fit  # noqa: E402
from utils import set_seed  # noqa: E402

CV_REPORT = REPORTS_DIR / "cv_gat_eeg_ecg_s42.json"
OUT_PATH = REPORTS_DIR / "validation_loss_folds_s42.json"
MODALITY = "eeg_ecg"
GUARD_TOLERANCE = 1e-6


def compute_validation_loss(model, val_loader, device):
    model.eval()
    total_loss = 0.0
    total_n = 0
    with torch.no_grad():
        for batch in val_loader:
            out = model(
                batch.x.to(device),
                batch.edge_index.to(device),
                batch.edge_weight.to(device),
                batch.batch.to(device),
            )
            y = batch.y.to(device).view(-1)
            total_loss += float(F.binary_cross_entropy(out, y, reduction="sum").item())
            total_n += int(y.size(0))
    return total_loss / max(total_n, 1)


_current_val_losses = None
_original_evaluate_fold = train_module.evaluate_fold


def _evaluate_fold_with_validation_loss(model, val_loader, nfm, val_idx,
                                        device, mil=False):
    metrics, probs = _original_evaluate_fold(
        model, val_loader, nfm, val_idx, device, mil=mil
    )
    if _current_val_losses is not None:
        _current_val_losses.append(compute_validation_loss(model, val_loader, device))
    return metrics, probs


train_module.evaluate_fold = _evaluate_fold_with_validation_loss


def run_fold(k, fold, nfm, graphs, params, seed, device):
    global _current_val_losses
    model_kwargs, cfg = config_from_params(params)
    model_kwargs["in_channels"] = int(nfm.n_features_per_node)
    cfg["sampler_seed"] = int(seed) + 1000 * int(k)
    set_seed(int(cfg["sampler_seed"]))

    model = GATv2Model(**model_kwargs)
    edge_index, edge_weight = graphs[k]
    _current_val_losses = []
    res = fit(
        model,
        nfm,
        fold,
        edge_index,
        edge_weight,
        config=cfg,
        device=device,
    )
    val_losses = list(_current_val_losses)
    _current_val_losses = None

    history = res.history
    epochs = [int(h["epoch"]) for h in history]
    train_loss = [float(h["train_loss"]) for h in history]
    val_auc = [float(h["auc"]) for h in history]

    if len(val_losses) != len(history):
        raise RuntimeError(
            f"fold {k}: logged {len(val_losses)} validation losses for "
            f"{len(history)} epochs"
        )
    if epochs != list(range(1, len(epochs) + 1)):
        raise RuntimeError(f"fold {k}: epochs are not strictly increasing by 1: {epochs}")
    if not (all(np.isfinite(train_loss)) and all(np.isfinite(val_losses))
            and all(np.isfinite(val_auc))):
        raise RuntimeError(f"fold {k}: non-finite value in loss or AUC arrays")

    return {
        "epoch": epochs,
        "train_loss": train_loss,
        "val_loss": [float(v) for v in val_losses],
        "val_auc": val_auc,
        "best_epoch": int(res.best_epoch),
        "best_auc": float(res.metrics.get("auc")),
        "batch_size": int(cfg["batch_size"]),
        "patience": int(cfg["patience"]),
        "max_epochs": int(cfg["max_epochs"]),
        "sampler_seed": int(cfg["sampler_seed"]),
    }, model


def main():
    started = time.perf_counter()
    cv = json.loads(CV_REPORT.read_text(encoding="utf-8"))
    seed = int(cv["seed"])
    selected_params = dict(cv["best_params"])

    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device: {device}; model seed: {seed}", flush=True)

    md = load_patient_outcomes()
    plan = build_plan(md, n_splits=int(cv["n_folds"]))
    sub = pl.load_features(strict=True, reference_patients=plan.cv_pool_patients)
    sub = sub[sub["Patient_ID"].isin(plan_patients(plan))]
    nfm = build_training_nfm(sub, MODALITY, include_late=True)
    store = precompute_plan_te(plan, jobs=1)
    graphs = build_fold_graphs(store, plan, DEFAULT_TOPOLOGY, MODALITY)

    folds_out = {}
    guard_rows = []
    all_best_epochs_matched = True

    for fold in plan.folds:
        k = int(fold.number)
        stored = cv["folds"][str(k)]
        params = dict(stored.get("best_params", selected_params))
        t0 = time.perf_counter()
        print(f"fold {k}/10: training...", flush=True)
        result, model = run_fold(k, fold, nfm, graphs, params, seed, device)
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        stored_auc = float(stored["auc"])
        stored_epoch = int(stored["best_epoch"])
        auc_diff = abs(result["best_auc"] - stored_auc)
        auc_match = bool(np.isfinite(result["best_auc"])
                         and auc_diff <= GUARD_TOLERANCE)
        epoch_match = bool(result["best_epoch"] == stored_epoch)

        print(
            f"fold {k}/10: epochs={len(result['epoch'])} "
            f"best_epoch={result['best_epoch']} (stored {stored_epoch}, "
            f"match={epoch_match}) auc={result['best_auc']:.12f} "
            f"(stored {stored_auc:.12f}, diff={auc_diff:.3e}, "
            f"guard={'PASS' if auc_match else 'FAIL'}) "
            f"elapsed={time.perf_counter() - t0:.1f}s",
            flush=True,
        )

        if not auc_match:
            raise SystemExit(
                f"fold {k}: reproduction guard failed: reproduced AUC "
                f"{result['best_auc']:.12f} != stored {stored_auc:.12f} "
                f"(abs diff {auc_diff:.3e} > {GUARD_TOLERANCE:g}); "
                "no artifact written"
            )
        if not epoch_match:
            raise SystemExit(
                f"fold {k}: self-check failed: reproduced best epoch "
                f"{result['best_epoch']} != stored best epoch {stored_epoch}; "
                "no artifact written"
            )
        all_best_epochs_matched &= epoch_match

        result["guard"] = {
            "stored_auc": stored_auc,
            "reproduced_auc": result["best_auc"],
            "abs_diff": auc_diff,
            "tolerance": GUARD_TOLERANCE,
            "passed": auc_match,
        }
        result["stored_best_epoch"] = stored_epoch
        result["best_epoch_matched"] = epoch_match
        folds_out[str(k)] = result
        guard_rows.append({
            "fold": k,
            "stored_auc": stored_auc,
            "reproduced_auc": result["best_auc"],
            "abs_diff": auc_diff,
            "guard_passed": auc_match,
            "stored_best_epoch": stored_epoch,
            "reproduced_best_epoch": result["best_epoch"],
            "best_epoch_matched": epoch_match,
        })

    elapsed = time.perf_counter() - started
    payload = {
        "model": "gat",
        "modality": MODALITY,
        "model_seed": seed,
        "seed": seed,
        "batch_size": int(selected_params["batch_size"]),
        "patience": int(folds_out["1"]["patience"]),
        "max_epochs": int(selected_params["max_epochs"]),
        "guard_tolerance": GUARD_TOLERANCE,
        "guard_all_passed": all(row["guard_passed"] for row in guard_rows),
        "all_best_epochs_matched": bool(all_best_epochs_matched),
        "late_window": True,
        "validation_loss_criterion": "binary_cross_entropy",
        "elapsed_seconds": elapsed,
        "folds": folds_out,
        "guard_summary": guard_rows,
    }
    OUT_PATH.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {OUT_PATH} | total runtime {elapsed:.1f}s", flush=True)


if __name__ == "__main__":
    main()
