#!/usr/bin/env python3
from __future__ import annotations

import io
import json
import subprocess
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/reports/eeg_only_collapse_diagnosis_s42.json"
NEAR_CONSTANT_SPAN = 0.01


def git(*args: str) -> bytes:
    return subprocess.check_output(
        ["git", *args], cwd=ROOT, stderr=subprocess.DEVNULL
    )


def git_text(*args: str) -> str:
    return git(*args).decode("utf-8", errors="replace")


def hist_prediction_stats(blob: str, path: str) -> dict | None:
    data = np.load(io.BytesIO(git("show", blob)), allow_pickle=True)
    if "prob" not in data:
        return None
    p = np.asarray(data["prob"], dtype=float)
    y = np.asarray(data["outcome"], dtype=int)
    pred = (p >= 0.5).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    sens = tp / (tp + fn) if tp + fn else 0.0
    spec = tn / (tn + fp) if tn + fp else 0.0
    best = {"accuracy": -1.0}
    for t in np.unique(p):
        pr = (p >= t).astype(int)
        acc = float((pr == y).mean())
        if acc > best["accuracy"]:
            best = {
                "threshold": float(t),
                "accuracy": acc,
                "predicted_positive": int(pr.sum()),
            }
    span = float(p.max() - p.min())
    return {
        "path": path,
        "git_blob": blob,
        "n": int(len(p)),
        "outcomes_0_good": int((y == 0).sum()),
        "outcomes_1_poor": int((y == 1).sum()),
        "min": float(p.min()),
        "max": float(p.max()),
        "span": span,
        "mean": float(p.mean()),
        "std": float(p.std()),
        "distinct_values": int(len(np.unique(p))),
        "threshold_0_5": {
            "predicted_positive": int(pred.sum()),
            "accuracy": float((pred == y).mean()),
            "sensitivity": float(sens),
            "specificity": float(spec),
            "balanced_accuracy": float(0.5 * (sens + spec)),
        },
        "best_single_threshold": best,
        "all_positive_accuracy": float((y == 1).mean()),
        "all_negative_accuracy": float((y == 0).mean()),
        "near_constant": bool(span < NEAR_CONSTANT_SPAN),
    }


def commits_containing(path: str, blob: str) -> list[str]:
    commits = git_text("log", "--all", "--format=%H", "--", path).splitlines()
    found = []
    for c in commits:
        try:
            if git_text("rev-parse", f"{c}:{path}").strip() == blob:
                found.append(c)
        except subprocess.CalledProcessError:
            pass
    return found


def commit_summary(rev: str) -> dict:
    line = git_text(
        "show", "-s", "--format=%h|%ad|%s", "--date=short", rev
    ).strip()
    short, date, subject = line.split("|", 2)
    return {"commit": rev, "short": short, "date": date, "subject": subject}


def checkpoint_summary(ref: str) -> dict:
    raw = git("show", ref)
    info = {"ref": ref, "bytes": len(raw)}
    try:
        import torch

        sd = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
        info["state_dict_keys"] = len(sd)
        info["convs_0_bias_shape"] = list(sd["convs.0.bias"].shape)
        info["classifier_weight_shape"] = list(sd["classifier.weight"].shape)
        info["classifier_bias"] = float(sd["classifier.bias"].item())
    except Exception as exc:
        info["state_dict_error"] = f"{type(exc).__name__}: {exc}"
    return info


def source_checks(rev: str) -> dict:
    train = git_text("show", f"{rev}:src/train.py")
    gat = git_text("show", f"{rev}:src/models/gat.py")
    dataset = git_text("show", f"{rev}:src/dataset.py")
    run = git_text("show", f"{rev}:src/run_experiments.py")
    return {
        "class_weighted_sampler_in_train": "make_class_weighted_sampler" in train,
        "global_mean_pool_in_gat": "global_mean_pool" in gat,
        "batchnorm_in_gat": "BatchNorm" in gat,
        "eval_mode_in_runner": ".eval()" in run,
        "early_stopping_patience_in_train": "patience" in train,
        "train_only_signal_scaler_in_dataset": "fit_signal_scaler" in dataset,
    }


def main() -> int:
    assert (ROOT / ".git").exists(), "run inside the repository"
    head = commit_summary(git_text("rev-parse", "HEAD").strip())

    objects = git_text("rev-list", "--objects", "--all").splitlines()
    blobs = {}
    for line in objects:
        parts = line.split(" ", 1)
        if len(parts) != 2:
            continue
        blob, path = parts
        if (
            path.startswith("results/predictions/holdout")
            and "eeg" in path
            and "eeg_ecg" not in path
            and path.endswith(".npz")
        ):
            blobs[blob] = path

    found = []
    for blob, path in sorted(blobs.items(), key=lambda item: item[1]):
        st = hist_prediction_stats(blob, path)
        if st is not None:
            found.append(st)

    near54 = [
        x for x in found if x["near_constant"] and x["n"] == 54
    ]
    near_other = [
        x for x in found if x["near_constant"] and x["n"] != 54
    ]
    assert near54, "no 54-patient near-constant EEG-only prediction blob found"
    primary = max(near54, key=lambda x: x["max"])
    primary_commits = commits_containing(primary["path"], primary["git_blob"])
    assert primary_commits, "primary near-constant blob has no containing commit"
    old_rev = min(
        primary_commits,
        key=lambda c: int(git_text("show", "-s", "--format=%ct", c).strip()),
    )

    ckpt_revs = []
    for rev in ("0aecda2", "HEAD"):
        try:
            ref = f"{rev}:results/models/gat_eeg_final_s42.pt"
            git("cat-file", "-e", ref)
            ckpt_revs.append(checkpoint_summary(ref) | commit_summary(rev))
        except subprocess.CalledProcessError:
            pass
    old_fold_blobs = git_text(
        "ls-tree", "-r", "0aecda2", "--", "results/models"
    ).splitlines()
    old_ckpt_paths = sorted(
        line.split("\t", 1)[1]
        for line in old_fold_blobs
        if "\tresults/models/gat_eeg_" in line
    )

    old_cv = json.loads(
        git_text("show", f"{old_rev}:results/reports/cv_gat_eeg_s42.json")
    )
    cur_cv = json.loads(
        (ROOT / "results/reports/cv_gat_eeg_s42.json").read_text()
    )
    old_fold_cfgs = {
        json.dumps(v["best_params"], sort_keys=True)
        for v in old_cv["folds"].values()
    }
    cur_fold_cfgs = {
        json.dumps(v["best_params"], sort_keys=True)
        for v in cur_cv["folds"].values()
    }
    old_best_fold = max(
        old_cv["folds"].values(),
        key=lambda v: float(v.get("auc", float("-inf"))),
    )
    old_holdout_ref = json.loads(
        git_text("show", f"{old_rev}:results/reports/holdout_gat_eeg_s42.json")
    )
    cur_holdout_ref = json.loads(
        (ROOT / "results/reports/holdout_gat_eeg_s42.json").read_text()
    )

    code_commits = []
    for rev in ("1b45f41", "d20d6e0", "73e523b", "c3d4188", "3d34a01"):
        try:
            code_commits.append(commit_summary(rev))
        except subprocess.CalledProcessError:
            pass

    current_blob = git_text(
        "rev-parse", "HEAD:results/predictions/holdout_gat_eeg_s42.npz"
    ).strip()
    current_stats = next(
        (x for x in found if x["git_blob"] == current_blob), None
    )

    report = {
        "tool": "scripts/diagnose_eeg_only_collapse.py",
        "seed": 42,
        "head": head,
        "searched": {
            "filesystem": [
                "results/predictions",
                "results/reports",
                "results/reports/histories",
                "results/models",
                "backups",
                "handoff",
                "logs",
                "scripts",
                "docs",
                "git history under results/predictions, results/reports, results/models",
            ],
            "git_revisions": [
                commit_summary(r)
                for r in (
                    "1c21ae7",
                    "e36bdb7",
                    "9f2ff55",
                    "5fd1d37",
                    "a728bf9",
                    "0a7684d",
                    "0aecda2",
                    "0f29544",
                    "ba13c06",
                    "bca447d",
                    "fff14e4",
                    "HEAD",
                )
                if git_text("cat-file", "-t", r).strip() == "commit"
            ],
            "notes": (
                "No untracked historical prediction arrays or checkpoints were "
                "found on disk; current results/predictions and results/models "
                "hold only the post-regeneration HEAD artefacts. Historical "
                "arrays and checkpoints survive as git blobs."
            ),
        },
        "found": {
            "primary_near_constant_54_patient_prediction": primary,
            "primary_blob_containing_commits": [
                commit_summary(c) for c in sorted(primary_commits)
            ],
            "earlier_near_constant_28_patient_predictions": near_other,
            "current_head_eeg_only_prediction": current_stats,
            "all_committed_holdout_eeg_only_prediction_blobs": found,
            "checkpoints": {
                "old_snapshot_commit": "0aecda2",
                "old_eeg_only_checkpoint_paths": old_ckpt_paths,
                "old_final_checkpoint": next(
                    (x for x in ckpt_revs if x["ref"].startswith("0aecda2:")),
                    None,
                ),
                "current_final_checkpoint": next(
                    (x for x in ckpt_revs if x["ref"].startswith("HEAD:")),
                    None,
                ),
            },
        },
        "configuration_comparison": {
            "old_reference_commit": commit_summary(old_rev),
            "old_cv_report": {
                "mean_auc": old_cv.get("mean_auc"),
                "std_auc": old_cv.get("std_auc"),
                "unique_fold_configs": len(old_fold_cfgs),
                "holdout_reference_fold_config": old_best_fold["best_params"],
                "holdout_reference_fold_auc": old_best_fold.get("auc"),
                "holdout_reference_best_epoch": old_best_fold.get("best_epoch"),
                "holdout_report": old_holdout_ref,
            },
            "current_cv_report": {
                "mean_auc": cur_cv.get("mean_auc"),
                "std_auc": cur_cv.get("std_auc"),
                "unique_fold_configs": len(cur_fold_cfgs),
                "shared_fold_config": json.loads(next(iter(cur_fold_cfgs))),
                "holdout_report": cur_holdout_ref,
            },
            "named_mechanism_checks_old": source_checks(old_rev),
            "named_mechanism_checks_current": source_checks("HEAD"),
            "source_changes_between_old_and_head": code_commits,
            "finding": (
                "The saved near-constant generation used independently selected "
                "per-fold HPO configurations (10 distinct fold configs) and "
                "refit the holdout from fold 1's config (hidden=128, n_layers=2, "
                "n_heads=16, dropout=0.2909, batch_size=16, max_epochs=144, "
                "artificial_mask_prob=0.2); the current EEG-only arm uses one "
                "shared configuration across all folds (hidden=64, n_layers=3, "
                "n_heads=8, dropout=0.1337, batch_size=16, max_epochs=90, "
                "artificial_mask_prob=0.0) and refit the holdout from fold 3. "
                "Class weighting, mean pooling, absence of BatchNorm layers, "
                "early stopping (patience 10) and train-only feature scaling "
                "are unchanged between the two revisions. Post-Nov-17 source "
                "changes also affect the EEG graph/features (self-loop and "
                "edge-weight normalisation, per-window TE and degenerate-window "
                "skip, mask-derived EEG observation bits). The old final "
                "checkpoint's shapes match fold 1's config and its classifier "
                "bias is near zero, consistent with the near-constant logits; "
                "causation is not isolated by saved artefacts alone because "
                "multiple config/code differences changed together."
            ),
        },
        "verdict": {
            "status": "recoverable",
            "evidence": (
                "Primary near-constant 54-patient array survives as git blob "
                f"{primary['git_blob']} at {primary['path']} in commits "
                + ", ".join(
                    commit_summary(c)["short"] for c in sorted(primary_commits)
                )
                + ", and the pre-fix EEG-only checkpoints survive at commit "
                "0aecda2. Recovery is a read-only git checkout/show of those "
                "blobs; no array or checkpoint was modified by this diagnosis."
            ),
            "recovery_command": (
                "git show "
                + primary["git_blob"]
                + " > /tmp/holdout_gat_eeg_s42_historical.npz"
            ),
        },
    }

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {OUT.relative_to(ROOT)}")
    print(
        f"near-constant span={primary['span']:.12g} "
        f"distinct={primary['distinct_values']} n={primary['n']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
