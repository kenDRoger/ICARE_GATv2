from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from graph import fold_graphs as fg  # noqa: E402
from graph.transfer_entropy import DEFAULT_TE_PARAMS, _TE_ALGO_VERSION  # noqa: E402
from paths import CONNECTIVITY_DIR  # noqa: E402
from run_experiments import build_plan, load_patient_outcomes  # noqa: E402

APP_TE_PARAMS = {"q": 3, "stride": 4}


def main() -> int:
    te_params = dict(DEFAULT_TE_PARAMS)
    params_tag = fg._params_tag(te_params)
    if params_tag != fg._params_tag(APP_TE_PARAMS):
        raise SystemExit(
            f"TE params {te_params} tag {params_tag} does not match the app's "
            f"{APP_TE_PARAMS} tag {fg._params_tag(APP_TE_PARAMS)}"
        )

    plan = build_plan(load_patient_outcomes(), n_splits=10)
    pids = plan.cv_pool_patients.tolist()
    pids_tag = fg._pids_tag(pids)
    cache_file = f"te_agg_holdout_-_{pids_tag}_{params_tag}.npz"
    cache_path = Path(CONNECTIVITY_DIR) / cache_file
    if not cache_path.exists():
        raise SystemExit(f"CV-pool TE cache missing: {cache_path}")

    with np.load(cache_path, allow_pickle=False) as data:
        te = data["te"]
    if te.shape != (20, 20) or not np.isfinite(te).all():
        raise SystemExit(f"unexpected TE matrix in {cache_path}: shape {te.shape}")

    spec = {
        "description": (
            "Canonical development-pool TE graph used to train and evaluate the "
            "multimodal GAT. Written once when the cohort graph was built; the "
            "Streamlit app reads this instead of reconstructing the pool patient "
            "ids from results/reports/cv_plan_42.json."
        ),
        "cache_file": cache_file,
        "pids_tag": pids_tag,
        "params_tag": params_tag,
        "te_params": te_params,
        "te_algo_version": _TE_ALGO_VERSION,
        "n_patients": len(pids),
        "kind": "cv_pool_mean",
        "topology": {
            "mode": fg.DEFAULT_TOPOLOGY["mode"],
            "k": fg.DEFAULT_TOPOLOGY["k"],
            "directed": fg.DEFAULT_TOPOLOGY["directed"],
            "weighted": fg.DEFAULT_TOPOLOGY["weighted"],
        },
    }
    out = Path(CONNECTIVITY_DIR) / "cohort_te.json"
    out.write_text(json.dumps(spec, indent=2) + "\n")
    print(f"wrote {out} ({len(pids)} patients, cache {cache_file})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
