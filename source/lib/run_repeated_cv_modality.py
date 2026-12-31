"""5x5 repeated stratified CV for the single-modality GAT arms (EEG-only, ECG-only).

The multimodal arms and the Random Forest carry this stability result; the two
single-modality arms do not, which leaves the paper's modality claim measured on
a single split. These arms share the multimodal winner's configuration (the
project runs singles as a controlled comparison, no extra HPO budget), so this
runner reuses `hpo.config_from_params` with the stored winner.

Run: .venv/bin/python source/lib/run_repeated_cv_modality.py --modality eeg ecg
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

SRC = Path(__file__).resolve().parent
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import features.parquet_loader as pl  # noqa: E402
import repeated_cv  # noqa: E402
from graph.fold_graphs import DEFAULT_TOPOLOGY, graph_for, node_indices  # noqa: E402
from graph.transfer_entropy import TransferEntropyStore  # noqa: E402
from hpo import config_from_params  # noqa: E402
from paths import REPORTS_DIR, ensure_dirs  # noqa: E402
from run_experiments import _build_gat, _build_nfm, build_plan, load_patient_outcomes  # noqa: E402
from train import fit  # noqa: E402
from utils import set_seed  # noqa: E402

log = logging.getLogger("repeated_cv_modality")


def winner_params() -> dict:
    summary = Path(REPORTS_DIR).parent / "hpo" / "hpo_summary_late.json"
    payload = json.loads(summary.read_text(encoding="utf-8"))
    return payload["best_params"]


def run_one(modality: str, seed: int, nfm, store, rep, model_kwargs, cfg) -> dict:
    idx = node_indices(modality)
    n_nodes = len(idx)
    fold_aucs = []
    for n, fold in enumerate(rep.folds):
        te = store.aggregate(list(fold.train))[np.ix_(idx, idx)]
        edge_index, edge_weight = graph_for(te, DEFAULT_TOPOLOGY, n_nodes)
        fold_cfg = dict(cfg)
        fold_cfg["sampler_seed"] = int(seed) + 1000 * n
        set_seed(int(seed) + 1000 * n)
        model = _build_gat(model_kwargs, SimpleNamespace(edge_feature=False), nfm=nfm)
        result = fit(model, nfm, fold, edge_index, edge_weight, config=fold_cfg,
                     device=None,
                     history_path=REPORTS_DIR / (
                         f"repeated_cv_{modality}_fold{n}_history_s{seed}.json"))
        fold_aucs.append(float(result.metrics.get("auc")))
        log.info("%s repeat %d fold %d val AUC %.4f", modality, fold.repeat,
                 fold.number, fold_aucs[-1])
    agg = repeated_cv.aggregate_auc(rep, fold_aucs)
    return {
        "model": f"gat_{modality}",
        "modality": modality,
        "seed": int(seed),
        "n_repeats": rep.n_repeats,
        "n_splits": rep.n_splits,
        "n_folds": agg["n_folds"],
        "n_patients": int(len(rep.patients)),
        "mean_auc": agg["mean_auc"],
        "sd_across_repeats": agg["sd_across_repeats"],
        "sd_across_folds": agg["sd_across_folds"],
        "repeat_means": agg["repeat_means"],
        "fold_aucs": fold_aucs,
        "selection": "multimodal winner configuration (singles run without extra HPO)",
        "note": "stability result; never a replacement for the 10-fold CV or holdout",
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--modality", nargs="+", default=["eeg", "ecg"],
                    choices=("eeg", "ecg", "eeg_ecg"))
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--jobs", type=int, default=4)
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                        datefmt="%H:%M:%S", stream=sys.stdout, force=True)
    ensure_dirs()

    md = load_patient_outcomes()
    plan = build_plan(md, n_splits=10)
    sub = pl.load_features(strict=False, reference_patients=plan.cv_pool_patients)
    keep = np.concatenate([plan.test_patients, plan.cv_pool_patients])
    sub = sub[sub["Patient_ID"].isin(keep)]

    rep = repeated_cv.build_repeated_plan(
        md["patient_id"], md["outcome_label"], n_repeats=5, n_splits=5,
        seed=int(args.seed))

    params = winner_params()
    model_kwargs, base_cfg = config_from_params(params)
    store = TransferEntropyStore()
    store.precompute([str(p) for p in md["patient_id"]], jobs=args.jobs)

    for modality in args.modality:
        nfm = _build_nfm(sub, modality, SimpleNamespace(late_window=True))
        payload = run_one(modality, args.seed, nfm, store, rep, model_kwargs, base_cfg)
        out = REPORTS_DIR / f"repeated_cv_{modality}_s{args.seed}.json"
        out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        log.info("written %s  mean %.4f (SD repeats %.4f, folds %.4f)", out.name,
                 payload["mean_auc"], payload["sd_across_repeats"],
                 payload["sd_across_folds"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
