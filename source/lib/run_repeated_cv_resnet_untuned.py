"""5x5 repeated stratified CV for the untuned 1-D ResNet baseline.

Uses the same 269-patient repeated plan and payload schema as the Random
Forest arm, but trains the fixed untuned ResNet configuration from
``run_experiments.RESNET_FIXED`` on the legacy processed signal clips.

Persistence:

* ``results/reports/repeated_cv_resnet_s42_checkpoint.json`` records every
  completed fold atomically; rerunning the script resumes after the last
  completed fold.
* The final report is written only after all 25 folds complete.
* Existing valid reports are never overwritten; a mismatched or invalid
  checkpoint/report aborts instead of being replaced.
"""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import logging
import math
import os
import sys
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

SRC = Path(__file__).resolve().parent
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import features.parquet_loader as pl  # noqa: E402
import repeated_cv  # noqa: E402
from dataset import SignalClipDataset, fit_signal_scaler  # noqa: E402
from models.resnet1d import ResNet1D  # noqa: E402
from paths import REPORTS_DIR, ensure_dirs  # noqa: E402
from run_experiments import (  # noqa: E402
    RESNET_FIXED,
    _build_nfm,
    _fit_resnet,
    _resnet_clip_rows,
    _resnet_in_channels,
    _subset_provider,
    load_patient_outcomes,
    make_class_weighted_sampler,
)
from train import _resolve_device  # noqa: E402
from utils import set_seed  # noqa: E402

log = logging.getLogger("repeated_cv_resnet_untuned")

N_REPEATS = repeated_cv.N_REPEATS
N_SPLITS = repeated_cv.N_SPLITS
SEED = 42
MODEL = "resnet"
MODALITY = "eeg_ecg"
SELECTION = "none (untuned baseline, fixed configuration)"
NOTE = ("stability result reported alongside the 10-fold CV and the "
        "holdout; never a replacement")


def report_path(seed=SEED, root=REPORTS_DIR):
    return Path(root) / f"repeated_cv_resnet_s{int(seed)}.json"


def checkpoint_path(seed=SEED, root=REPORTS_DIR):
    return Path(root) / f"repeated_cv_resnet_s{int(seed)}_checkpoint.json"


def fold_seed(seed, fold_index):
    return int(seed) + 1000 * int(fold_index)


def _plan_digest(rep, seed):
    payload = {
        "model": MODEL,
        "modality": MODALITY,
        "seed": int(seed),
        "n_repeats": rep.n_repeats,
        "n_splits": rep.n_splits,
        "patients": sorted(str(p) for p in rep.patients),
        "folds": [
            {
                "index": i,
                "repeat": int(f.repeat),
                "fold": int(f.number),
                "repeat_seed": int(f.seed),
                "val": sorted(str(p) for p in f.val),
            }
            for i, f in enumerate(rep.folds)
        ],
        "config": dict(RESNET_FIXED),
        "seed_rule": "seed + 1000 * fold_index",
    }
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def _payload(rep, agg, fold_aucs, seed):
    return {
        "model": MODEL,
        "modality": MODALITY,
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
        "selection": SELECTION,
        "note": NOTE,
    }


def _write_json_atomic(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp",
                                    dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, path)
        dirfd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(dirfd)
        finally:
            os.close(dirfd)
    except BaseException:
        try:
            os.unlink(tmp_name)
        except FileNotFoundError:
            pass
        raise


def _acquire_lock(seed):
    root = Path(tempfile.gettempdir())
    key = hashlib.sha256(str(Path(REPORTS_DIR).resolve()).encode()).hexdigest()[:12]
    path = root / f"icare_repeated_cv_resnet_s{int(seed)}_{key}.lock"
    fh = open(path, "a+", encoding="utf-8")
    try:
        fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError as exc:
        fh.close()
        raise SystemExit(f"another repeated-CV run holds the lock: {path}: {exc}")
    return fh


def _is_finite_number(value):
    return (isinstance(value, (int, float)) and not isinstance(value, bool)
            and math.isfinite(float(value)))


_REPORT_KEYS = {
    "model", "modality", "seed", "n_repeats", "n_splits", "n_folds",
    "n_patients", "mean_auc", "sd_across_repeats", "sd_across_folds",
    "repeat_means", "fold_aucs", "selection", "note",
}


def _validate_existing_report(path, rep, seed):
    try:
        body = json.loads(Path(path).read_text(encoding="utf-8"))
    except Exception as exc:
        raise SystemExit(f"existing report is unreadable; refusing to overwrite: {path}: {exc}")
    if not isinstance(body, dict) or set(body) != _REPORT_KEYS:
        raise SystemExit(
            f"existing report has an unexpected schema; refusing to overwrite: {path}"
        )
    expected = {
        "model": MODEL,
        "modality": MODALITY,
        "seed": int(seed),
        "n_repeats": rep.n_repeats,
        "n_splits": rep.n_splits,
        "n_folds": 25,
        "n_patients": int(len(rep.patients)),
        "selection": SELECTION,
        "note": NOTE,
    }
    bad = {k: (body.get(k), v) for k, v in expected.items() if body.get(k) != v}
    if bad:
        raise SystemExit(
            f"existing report does not match this run; refusing to overwrite: {path}: {bad}"
        )
    fold_aucs = body.get("fold_aucs")
    if (not isinstance(fold_aucs, list) or len(fold_aucs) != 25
            or not all(_is_finite_number(x) for x in fold_aucs)):
        raise SystemExit(
            f"existing report has no valid complete 25-fold AUC list; refusing to overwrite: {path}"
        )
    agg = repeated_cv.aggregate_auc(rep, [float(x) for x in fold_aucs])
    expected_numbers = {
        "mean_auc": agg["mean_auc"],
        "sd_across_repeats": agg["sd_across_repeats"],
        "sd_across_folds": agg["sd_across_folds"],
    }
    for key, value in expected_numbers.items():
        if not _is_finite_number(body.get(key)) or abs(float(body[key]) - float(value)) > 1e-12:
            raise SystemExit(
                f"existing report {key} disagrees with its fold AUCs; refusing to overwrite: {path}"
            )
    means = body.get("repeat_means")
    expected_means = [float(x) for x in agg["repeat_means"]]
    if (not isinstance(means, list) or len(means) != len(expected_means)
            or not all(_is_finite_number(x) for x in means)
            or any(abs(float(x) - y) > 1e-12 for x, y in zip(means, expected_means))):
        raise SystemExit(
            f"existing report repeat_means disagrees with its fold AUCs; refusing to overwrite: {path}"
        )
    return body


def _validate_checkpoint(state, rep, seed):
    if not isinstance(state, dict) or state.get("version") != 1:
        raise SystemExit("checkpoint has invalid version; refusing to overwrite")
    if state.get("signature") != _plan_digest(rep, seed):
        raise SystemExit("checkpoint does not match this run; refusing to overwrite")
    completed = state.get("completed")
    if not isinstance(completed, dict):
        raise SystemExit("checkpoint has invalid completed map; refusing to overwrite")
    keys = sorted(completed, key=lambda k: (len(k), k))
    canonical = [str(i) for i in range(len(rep.folds))]
    if any((not isinstance(k, str) or not k.isdigit() or str(int(k)) != k
            or int(k) >= len(rep.folds)) for k in completed):
        raise SystemExit("checkpoint has a non-canonical fold key; refusing to overwrite")
    if [str(i) for i in sorted(int(k) for k in completed)] != canonical[:len(completed)]:
        raise SystemExit("checkpoint completed folds are not a contiguous prefix; refusing to overwrite")
    for index, fold in enumerate(rep.folds):
        key = str(index)
        if key not in completed:
            continue
        done = completed[key]
        if not isinstance(done, dict):
            raise SystemExit(f"checkpoint fold {index} is invalid; refusing to overwrite")
        expected = {
            "index": index,
            "repeat": int(fold.repeat),
            "fold": int(fold.number),
            "repeat_seed": int(fold.seed),
            "sampler_seed": fold_seed(seed, index),
        }
        bad = {k: (done.get(k), v) for k, v in expected.items() if done.get(k) != v}
        if bad:
            raise SystemExit(
                f"checkpoint fold {index} identity mismatch ({bad}); refusing to overwrite"
            )
        if not _is_finite_number(done.get("auc")):
            raise SystemExit(f"checkpoint fold {index} has non-finite AUC; refusing to overwrite")
        if not isinstance(done.get("best_epoch"), int) or isinstance(done.get("best_epoch"), bool) or done["best_epoch"] < 1:
            raise SystemExit(f"checkpoint fold {index} has invalid best_epoch; refusing to overwrite")
        for key_n in ("n_train", "n_val"):
            value = done.get(key_n)
            if not isinstance(value, int) or isinstance(value, bool) or value < 1:
                raise SystemExit(f"checkpoint fold {index} has invalid {key_n}; refusing to overwrite")
        if not _is_finite_number(done.get("elapsed_seconds")) or float(done["elapsed_seconds"]) < 0:
            raise SystemExit(f"checkpoint fold {index} has invalid elapsed_seconds; refusing to overwrite")
    return completed


def _validate_completed_counts(completed, rep, nfm):
    for index in range(len(completed)):
        fold = rep.folds[index]
        done = completed[str(index)]
        tr = rep.clips_for(fold.train, nfm)
        va = rep.clips_for(fold.val, nfm)
        if done["n_train"] != len(tr) or done["n_val"] != len(va):
            raise SystemExit(
                f"checkpoint fold {index} row counts do not match the plan; refusing to overwrite"
            )


def _fit_one_fold(rep, nfm, full_ds, args, fold, index, checkpoint):
    cfg = dict(RESNET_FIXED)
    cfg["sampler_seed"] = fold_seed(args.seed, index)
    tr = rep.clips_for(fold.train, nfm)
    va = rep.clips_for(fold.val, nfm)
    train_rows, train_labels = _resnet_clip_rows(nfm, tr)
    val_rows, val_labels = _resnet_clip_rows(nfm, va)

    set_seed(cfg["sampler_seed"])
    scaler = fit_signal_scaler(_subset_provider(full_ds, tr),
                               modality=MODALITY, mask_concat=args.mask_concat)
    train_ds = SignalClipDataset(train_rows, train_labels, modality=MODALITY,
                                 mask_concat=args.mask_concat, scaler=scaler)
    val_ds = SignalClipDataset(val_rows, val_labels, modality=MODALITY,
                               mask_concat=args.mask_concat, scaler=scaler)
    sampler = make_class_weighted_sampler(train_labels,
                                          seed=cfg["sampler_seed"])
    from run_experiments import make_host_xy_loader
    train_loader = make_host_xy_loader(train_ds, sampler, cfg["batch_size"],
                                       args.device)
    val_loader = make_host_xy_loader(val_ds, None, cfg["batch_size"],
                                     args.device)
    set_seed(cfg["sampler_seed"])
    model = ResNet1D(in_channels=_resnet_in_channels(MODALITY, args.mask_concat),
                     channels=cfg["channels"], depth=cfg["depth"],
                     dropout=cfg["dropout"])
    fitted = _fit_resnet(model, train_loader, val_loader, val_ds, cfg,
                         args.device)
    auc = float(fitted["best_auc"])
    best_epoch = int(fitted["best_epoch"])
    del train_loader, val_loader, model, train_ds, val_ds
    if getattr(args.device, "type", None) == "cuda":
        import torch
        torch.cuda.empty_cache()
    return {
        "index": int(index),
        "repeat": int(fold.repeat),
        "fold": int(fold.number),
        "repeat_seed": int(fold.seed),
        "sampler_seed": int(cfg["sampler_seed"]),
        "n_train": int(len(tr)),
        "n_val": int(len(va)),
        "auc": auc,
        "best_epoch": best_epoch,
        "elapsed_seconds": round(time.perf_counter() - checkpoint["fold_started"], 1),
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))
    ap.add_argument("--dry-run", action="store_true",
                    help="print the plan, config, paths and checkpoint state; write nothing")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s",
                        datefmt="%H:%M:%S", stream=sys.stdout, force=True)

    ensure_dirs()
    out_path = report_path(args.seed)
    ckpt_path = checkpoint_path(args.seed)

    md = load_patient_outcomes()
    rep = repeated_cv.build_repeated_plan(
        md["patient_id"], md["outcome_label"], n_repeats=N_REPEATS,
        n_splits=N_SPLITS, seed=int(args.seed))

    if args.dry_run:
        print("repeated CV, untuned 1-D ResNet — DRY RUN: no training, no file written")
        print("plan: %d repetitions x %d folds = %d evaluation folds over %d patients (no holdout)"
              % (rep.n_repeats, rep.n_splits, len(rep.folds), len(rep.patients)))
        print("config:", json.dumps(RESNET_FIXED, sort_keys=True))
        print("seed rule: seed + 1000 * fold_index (0..%d)" % (len(rep.folds) - 1))
        print("target: %s [%s]" % (out_path, "EXISTS" if out_path.exists() else "free"))
        print("checkpoint: %s [%s]" % (ckpt_path, "EXISTS" if ckpt_path.exists() else "free"))
        return 0

    lock_fh = _acquire_lock(args.seed)
    try:
        if out_path.exists():
            body = _validate_existing_report(out_path, rep, args.seed)
            log.info("complete report already exists; leaving it untouched: %s", out_path)
            log.info("mean AUC %.4f", body["mean_auc"])
            return 0

        args.device = _resolve_device(None if args.device == "auto" else args.device)
        args.mask_concat = False
        signature = _plan_digest(rep, args.seed)
        if ckpt_path.exists():
            try:
                state = json.loads(ckpt_path.read_text(encoding="utf-8"))
            except Exception as exc:
                raise SystemExit(
                    f"checkpoint is unreadable; refusing to overwrite: {ckpt_path}: {exc}")
            _validate_checkpoint(state, rep, args.seed)
            saved_device = state.get("device")
            if saved_device is None:
                state["device"] = str(args.device)
            elif saved_device != str(args.device):
                raise SystemExit(
                    "checkpoint was trained on %s but this run resolves %s; refusing to mix devices"
                    % (saved_device, args.device))
            log.info("resuming checkpoint %s with %d/%d folds complete",
                     ckpt_path, len(state["completed"]), len(rep.folds))
        else:
            state = {
                "version": 1,
                "signature": signature,
                "device": str(args.device),
                "model": MODEL,
                "modality": MODALITY,
                "seed": int(args.seed),
                "plan": {"n_repeats": rep.n_repeats, "n_splits": rep.n_splits,
                         "n_patients": int(len(rep.patients)),
                         "folds": len(rep.folds)},
                "config": dict(RESNET_FIXED),
                "completed": {},
            }
            _write_json_atomic(ckpt_path, state)

        log.info("device=%s | %d folds | target=%s", args.device, len(rep.folds), out_path)

        sub = pl.load_features(strict=False, reference_patients=rep.patients)
        sub = sub[sub["Patient_ID"].isin(rep.patients)]
        nfm = _build_nfm(sub, MODALITY, SimpleNamespace(late_window=True))
        rows_all, labels_all = _resnet_clip_rows(nfm, np.arange(nfm.n_clips))
        full_ds = SignalClipDataset(rows_all, labels_all, modality=MODALITY,
                                    mask_concat=args.mask_concat)
        _validate_completed_counts(state["completed"], rep, nfm)

        for index, fold in enumerate(rep.folds):
            key = str(index)
            if key in state["completed"]:
                done = state["completed"][key]
                log.info("fold %2d/%d already complete: repeat %d fold %d AUC %.4f",
                         index + 1, len(rep.folds), fold.repeat, fold.number,
                         float(done["auc"]))
                continue
            set_seed(fold_seed(args.seed, index))
            state["fold_started"] = time.perf_counter()
            record = _fit_one_fold(rep, nfm, full_ds, args, fold, index, state)
            state.pop("fold_started", None)
            state["completed"][key] = record
            _write_json_atomic(ckpt_path, state)
            log.info("fold %2d/%d repeat %d fold %d AUC %.4f (ep %d) saved",
                     index + 1, len(rep.folds), fold.repeat, fold.number,
                     record["auc"], record["best_epoch"])

        fold_aucs = [float(state["completed"][str(i)]["auc"])
                     for i in range(len(rep.folds))]
        agg = repeated_cv.aggregate_auc(rep, fold_aucs)
        body = _payload(rep, agg, fold_aucs, args.seed)
        if out_path.exists():
            existing = _validate_existing_report(out_path, rep, args.seed)
            if existing != body:
                raise SystemExit(
                    "target appeared during the run with different contents; refusing to overwrite: %s"
                    % out_path)
            log.info("target already exists with identical contents; left untouched: %s", out_path)
            return 0
        _write_json_atomic(out_path, body)
        log.info("written: %s  mean AUC %.4f (SD repeats %.4f, folds %.4f)",
                 out_path.name, body["mean_auc"], body["sd_across_repeats"],
                 body["sd_across_folds"])
        return 0
    finally:
        lock_fh.close()


if __name__ == "__main__":
    raise SystemExit(main())
