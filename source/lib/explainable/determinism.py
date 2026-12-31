import json
import sys

import numpy as np

from explainable import loader as L

TOL_SAME = 1e-6
TOL_DEVICE = 1e-5
TOL_ARCHIVE = 1e-6
MIN_WEIGHT_EFFECT = 1e-3


def _sweep(bundle, device):
    model, nfm, ei, ew = (bundle['model'], bundle['nfm'],
                          bundle['edge_index'], bundle['edge_weight'])
    model.to(device).eval()
    return {pid: L.patient_probability(model, nfm, pid, ei, ew, device)
            for pid in bundle['pids']}


def _worst(a, b):
    keys = sorted(set(a) & set(b))
    diffs = {k: abs(a[k] - b[k]) for k in keys}
    worst = max(diffs, key=diffs.get) if diffs else None
    return (diffs[worst] if worst else float('nan')), worst


def _weight_effect(bundle, pid='0754', device='cpu'):
    model, nfm, ei, ew = (bundle['model'], bundle['nfm'],
                          bundle['edge_index'], bundle['edge_weight'])
    model.to(device).eval()
    zero = L.patient_probability(model, nfm, pid, ei,
                                 np.zeros_like(ew), device)
    one = L.patient_probability(model, nfm, pid, ei,
                                np.ones_like(ew), device)
    return abs(zero - one), zero, one


def main(argv=None):
    import torch
    argv = sys.argv[1:] if argv is None else argv
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    bundle = L.load_all(device='cpu')
    print('== inference determinism gate: %d holdout patients =='
          % len(bundle['pids']))
    print('archived probabilities:', len(bundle['archive']))

    runs = {}
    runs['cpu_1'] = _sweep(bundle, 'cpu')
    runs['cpu_2'] = _sweep(bundle, 'cpu')
    if device == 'cuda':
        runs['cuda_1'] = _sweep(bundle, 'cuda')
        runs['cuda_2'] = _sweep(bundle, 'cuda')
    bundle['model'].cpu()

    checks = []
    d, who = _worst(runs['cpu_1'], runs['cpu_2'])
    checks.append(dict(name='cpu_repeat', delta=d, patient=who,
                       tol=TOL_SAME, requires='cuda' if False else None))
    if device == 'cuda':
        d2, who2 = _worst(runs['cuda_1'], runs['cuda_2'])
        checks.append(dict(name='cuda_repeat', delta=d2, patient=who2,
                           tol=TOL_SAME))
        d3, who3 = _worst(runs['cpu_1'], runs['cuda_1'])
        checks.append(dict(name='cpu_vs_cuda', delta=d3, patient=who3,
                           tol=TOL_DEVICE))
    if bundle['archive']:
        d4, who4 = _worst(runs['cpu_1'], bundle['archive'])
        checks.append(dict(name='vs_archive', delta=d4, patient=who4,
                           tol=TOL_ARCHIVE))
    eff, zero, one = _weight_effect(bundle)
    checks.append(dict(name='edge_weight_effect', delta=eff, patient='0754',
                       tol=MIN_WEIGHT_EFFECT, invert=True,
                       zero_weights=zero, unit_weights=one))

    failed = []
    for c in checks:
        ok = c['delta'] >= c['tol'] if c.get('invert') else c['delta'] < c['tol']
        c['pass'] = bool(ok)
        if not ok:
            failed.append(c['name'])
        print('  [%s] %-18s delta %.3e  (tol %s%.0e)%s'
              % ('PASS' if ok else 'FAIL', c['name'], c['delta'],
                 '>=' if c.get('invert') else '<', c['tol'],
                 '' if c['patient'] is None else '  worst=%s' % c['patient']))

    out = bundle['root'] / 'results' / 'reports' / (
        'inference_determinism_gat_%s_s%d.json' % (L.MODALITY, L.SEED))
    out.write_text(json.dumps({
        'tool': 'explainable.determinism',
        'modality': L.MODALITY, 'seed': L.SEED,
        'n_patients': len(bundle['pids']),
        'device': device,
        'call_form': 'model(x, edge_index, edge_weight) per clip, no batch, '
                     'attention not requested',
        'checks': checks,
        'verdict': 'fail' if failed else 'pass',
        'failed': failed,
        'probabilities': runs,
    }, indent=2))
    print('verdict: %s  -> %s' % ('FAIL' if failed else 'PASS',
                                  out.relative_to(bundle['root'])))
    return 1 if failed else 0


if __name__ == '__main__':
    sys.exit(main())
