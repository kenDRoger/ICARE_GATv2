
import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from paths import PLOTS_DIR, REPORTS_DIR, RESULTS_DIR, display_path  # noqa: E402

RESULTS = RESULTS_DIR


def _load_histories(pattern):
    out = {}
    for f in sorted(RESULTS.glob(pattern)):
        try:
            d = json.loads(f.read_text())
        except Exception:
            continue
        if d.get('history'):
            d.setdefault('fold', _fold_from_name(f.stem))
            out[f.stem] = d
    return out


def _fold_from_name(stem):
    m = re.search(r'fold(\d+)', stem)
    return int(m.group(1)) if m else None


def describe(histories):
    rows = []
    for label, d in sorted(histories.items()):
        h = d['history']
        aucs = [r.get('auc') for r in h]
        first = aucs[0] if aucs else None
        finite = [a for a in aucs if a is not None and np.isfinite(a)]
        rows.append({
            'source': label,
            'fold': d.get('fold'),
            'epochs_run': len(h),
            'epoch1_auc': first,
            'best_epoch': d.get('best_epoch'),
            'best_auc': max(finite) if finite else None,
            'first_epoch_loss': h[0].get('train_loss') if h else None,
            'last_epoch_loss': h[-1].get('train_loss') if h else None,
            'peaked_at_epoch_1_or_2': bool(d.get('best_epoch') in (1, 2)),
        })
    return rows


def plot(histories, outdir):
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except Exception as exc:
        return f'{type(exc).__name__}: {exc}'

    outdir.mkdir(parents=True, exist_ok=True)
    for key, ylab, fname in (('train_loss', 'training loss', 'loss_curves_s42.png'),
                             ('auc', 'validation AUC', 'val_auc_curves_s42.png')):
        fig, ax = plt.subplots(figsize=(7, 4))
        for label, d in sorted(histories.items()):
            ep = [r['epoch'] for r in d['history']]
            y = [r.get(key) for r in d['history']]
            ax.plot(ep, y, lw=1, label=label.split('_')[-1])
        ax.set_xlabel('epoch')
        ax.set_ylabel(ylab)
        ax.set_title(ylab + ' per fold')
        if len(histories) <= 12:
            ax.legend(fontsize=6, ncol=2)
        fig.tight_layout()
        fig.savefig(outdir / fname, dpi=150)
        plt.close(fig)
    return str(outdir)


def overfit_check(n_clips=20, epochs=80, seed=0):
    import torch
    from pathlib import Path as _P
    from features.parquet_loader import load_features
    from features.node_features import build_training_nfm
    from graph.adjacency import build_adjacency
    from models.gat import GATv2Model
    from train import fit, set_seed

    df = load_features(strict=False)
    probe = build_training_nfm(df[df['Patient_ID'].isin(
        sorted(df['Patient_ID'].unique())[:60])], 'eeg_ecg', include_late=False)
    pids_probe = np.asarray(probe.patient_ids)
    y = np.asarray(getattr(probe, 'labels', []))
    per_patient = {p: float(y[pids_probe == p].mean())
                   for p in np.unique(pids_probe) if (pids_probe == p).any()}
    good = [p for p, v in per_patient.items() if v > 0.5][:3]
    poor = [p for p, v in per_patient.items() if v <= 0.5][:3]
    if not good or not poor:
        raise RuntimeError('one-class subset: cannot measure a train AUC')
    keep = good + poor

    nfm = build_training_nfm(df[df['Patient_ID'].isin(keep)], 'eeg_ecg',
                             include_late=False)
    pids = np.unique(np.asarray(nfm.patient_ids))
    n = int(nfm.n_nodes)
    ei, ew = build_adjacency(np.ones((n, n), dtype=np.float32), n,
                             mode='topk', k=5)
    fold = type('Fold', (), {'train': pids, 'val': pids})()
    label_rate = float(np.asarray(nfm.labels).mean())

    set_seed(seed)
    model = GATv2Model(hidden=16, n_layers=2, n_heads=2)
    res = fit(model, nfm, fold, ei, ew,
              config={'max_epochs': epochs, 'patience': epochs + 1,
                      'artificial_mask_prob': 0.0},
              device=None)
    aucs = [r.get('auc') for r in res.history if r.get('auc') is not None]
    return {'patients': int(len(pids)),
            'clips': int(len(np.asarray(nfm.patient_ids))),
            'label_rate': round(label_rate, 3),
            'epochs': int(len(res.history)),
            'train_auc_first': float(aucs[0]) if aucs else None,
            'train_auc_best': float(max(aucs)) if aucs else None,
            'passes': bool(aucs and max(aucs) >= 0.95)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--skip-overfit', action='store_true')
    args = ap.parse_args()

    search = _load_histories('reports/histories/*.json')
    seen = {(k.split('_fold_')[0], k.split('_fold_')[-1]) for k in search}
    for k, v in _load_histories('hpo/tasks/trial_*/fold_*_history.json').items():
        if not any(s[1] == k.replace('fold_', '') for s in seen):
            search[k] = v
    refit = {**_load_histories('reports/gat_fold*_history_s*.json'),
             **_load_histories('reports/gat_*_fold*_history_s*.json')}
    print(f'histories: search={len(search)} refit={len(refit)}')

    rows = describe({**search, **refit})
    report = {'folds_with_history': len(rows), 'folds': rows}
    untrained = [r for r in rows if r['peaked_at_epoch_1_or_2']]
    report['folds_peaking_at_epoch_1_or_2'] = len(untrained)
    report['search_histories'] = len(search)
    report['refit_histories'] = len(refit)

    if rows:
        plot({**search, **refit}, PLOTS_DIR)
        _p = lambda v: f'{v:.3f}' if isinstance(v, float) else str(v)  # noqa: E731
        print(f"{'source':<34}{'ep':>4}{'ep1 AUC':>9}{'best ep':>9}{'best AUC':>10}")
        for r in rows[:20]:
            print(f"{r['source'][:34]:<34}{r['epochs_run']:>4}"
                  f"{_p(r['epoch1_auc']):>9}{_p(r['best_epoch']):>9}{_p(r['best_auc']):>10}")
        print(f'folds peaking at epoch 1-2 (did not train): {len(untrained)}')

    if not args.skip_overfit:
        try:
            ov = overfit_check()
            report['overfit_subset'] = ov
            verdict = 'PASS' if ov['passes'] else 'FAIL'
            print(f"overfit-a-subset: {ov['clips']} clips, {ov['epochs']} epochs, "
                  f"train AUC first={ov['train_auc_first']:.3f} "
                  f"best={ov['train_auc_best']:.3f} -> {verdict}")
        except Exception as exc:
            report['overfit_subset_error'] = f'{type(exc).__name__}: {exc}'
            print('overfit-a-subset: ERROR', report['overfit_subset_error'])

    out = REPORTS_DIR / 'training_diagnostics_s42.json'
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2))
    print('written:', display_path(out))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
