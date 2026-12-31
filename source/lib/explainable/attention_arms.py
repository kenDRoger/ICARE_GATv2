import json
import sys

import numpy as np

from explainable import edge_attention as EA
from explainable import loader as L
from explainable import occlusion as O
from features.node_features import ECG_NODE_INDEX
from paths import REPORTS_DIR

SEED = L.SEED
TOL = 1e-3
ARMS = (('multimodal', 'eeg_ecg'), ('eeg_only', 'eeg'), ('ecg_only', 'ecg'))
TOP_K = 5
NOTE_ABSENT = ('No cross-modal edge exists in this arm: the graph has no node '
               'for the missing modality. Cross-modal attention over an '
               'absent or zeroed side would be a function of the bias terms, '
               'not of physiology, so no value is reported.')


def node_kinds(modality, n_nodes):
    if modality == 'eeg':
        return ['eeg'] * n_nodes
    if modality == 'ecg':
        return ['ecg'] * n_nodes
    n_eeg = max(0, n_nodes - 1)
    return ['eeg'] * n_eeg + ['ecg'] * (n_nodes - n_eeg)


def node_names(modality, n_nodes):
    if modality == 'ecg':
        return ['ECG'] * n_nodes
    names = list(O.eeg_names()[:min(int(ECG_NODE_INDEX), n_nodes)])
    return names + ['ECG'] * (n_nodes - len(names))


def family_share(records, predicate):
    real_total = sum(r['mean_attention'] for r in records if not r['self_loop'])
    if real_total <= 0:
        return None
    return float(sum(r['mean_attention'] for r in records
                     if not r['self_loop'] and predicate(r)) / real_total)


def rank_edges(records, predicate, k=None):
    rows = sorted((r for r in records if predicate(r)),
                  key=lambda r: (-r['mean_attention'], r.get('index', 0)))
    return rows[:k] if k else rows


def _brief(row):
    return dict(edge='%s->%s' % (row['src_name'], row['dst_name']),
                mean_attention=row['mean_attention'],
                attention_share=row.get('attention_share'))


def cross_modal_summary(records, kinds, n_patients):
    def is_cross(r):
        return kinds[r['src']] != kinds[r['dst']] and not r['self_loop']

    if not any(is_cross(r) for r in records):
        return dict(available=False, n_edges=0, n_patients=n_patients,
                    attention_share=None, top_edges=[], note=NOTE_ABSENT)
    return dict(available=True, n_edges=int(sum(is_cross(r) for r in records)),
                n_patients=n_patients,
                attention_share=family_share(records, is_cross),
                top_edges=[_brief(r) for r in rank_edges(records, is_cross, TOP_K)],
                note='Cross-modal edges connect an EEG node to the ECG/HRV node.')


def spearman_shared(records_a, records_b, kinds):
    from scipy.stats import spearmanr

    def within_eeg(r):
        return (not r['self_loop'] and kinds[r['src']] == kinds[r['dst']]
                == 'eeg')

    a = {'%s->%s' % (r['src_name'], r['dst_name']): r['mean_attention']
         for r in records_a if within_eeg(r)}
    b = {'%s->%s' % (r['src_name'], r['dst_name']): r['mean_attention']
         for r in records_b if within_eeg(r)}
    shared = sorted(set(a) & set(b))
    rho = spearmanr([a[e] for e in shared], [b[e] for e in shared]).statistic
    return dict(family='within-EEG (EEG->EEG) real edges, directed',
                n_edges=len(shared),
                rho=float(rho) if np.isfinite(rho) else None,
                edges=shared)


def _arm(modality, seed, device):
    b = L.load_all(modality, seed, device)
    model, nfm = b['model'], b['nfm']
    ei, ew = b['edge_index'], b['edge_weight']
    pids = [p for p in b['pids'] if p in set(nfm.patient_ids)]
    n_nodes = int(ei.max()) + 1
    kinds = node_kinds(modality, n_nodes)
    names = node_names(modality, n_nodes)

    intact = O.intact_probabilities(model, nfm, pids, ei, ew, device)
    from attribution_eeg_only import ensure_reproduces
    dev, dev_pid = ensure_reproduces(intact, b['archive'], TOL)

    table = O.edge_table(ei, ew)
    for row in table:
        row['src_name'] = names[row['src']]
        row['dst_name'] = names[row['dst']]

    att = EA.patient_edge_attention(model, nfm, pids, ei, ew, device)
    records = EA.edge_records(table, pids, att)
    total_real = sum(r['mean_attention'] for r in records if not r['self_loop'])
    for r in records:
        r['attention_share'] = (None if r['self_loop'] or total_real <= 0
                                else r['mean_attention'] / total_real)

    def eeg_pair(r):
        return (not r['self_loop'] and kinds[r['src']] == kinds[r['dst']]
                == 'eeg')

    def self_loop(r):
        return r['self_loop']

    cross = cross_modal_summary(records, kinds, len(pids))
    eeg_rows = rank_edges(records, eeg_pair)
    loop_rows = rank_edges(records, self_loop)
    return dict(
        arm=modality, modality=modality, model=b['meta']['model_file'],
        n_patients=len(pids), patients=pids,
        n_nodes=n_nodes, n_edges=len(records),
        n_real_edges=int(sum(not r['self_loop'] for r in records)),
        reproduction=dict(largest_abs_deviation=dev, patient=dev_pid,
                          tolerance=TOL, n_patients=len(pids)),
        node_names=names, node_kinds=kinds,
        real_edge_attention_total=float(total_real),
        eeg_to_eeg=dict(
            n_edges=len(eeg_rows), n_patients=len(pids),
            attention_share=family_share(records, eeg_pair),
            top_edges=[_brief(r) for r in eeg_rows[:TOP_K]],
            note=('Real off-diagonal EEG->EEG edges; self-loops excluded.'
                  if eeg_rows else
                  'No EEG->EEG edge exists in this arm: the graph carries '
                  'only the ECG node.')),
        cross_modal=cross,
        self_loop=dict(
            n_edges=len(loop_rows), n_patients=len(pids),
            top_edges=[_brief(r) for r in loop_rows[:TOP_K]]),
        edges=records,
    )


def main():
    arms = {}
    for key, modality in ARMS:
        print('== %s (%s) ==' % (key, modality))
        arms[key] = _arm(modality, SEED, 'cpu')
        a = arms[key]
        print('  %d patients, %d nodes, %d edges (%d real), guard %.3g'
              % (a['n_patients'], a['n_nodes'], a['n_edges'],
                 a['n_real_edges'], a['reproduction']['largest_abs_deviation']))
        for r in a['eeg_to_eeg']['top_edges']:
            print('  EEG->EEG  %-8s attention %.6f share %.4f'
                  % (r['edge'], r['mean_attention'], r['attention_share']))
        if a['cross_modal']['available']:
            for r in a['cross_modal']['top_edges']:
                print('  cross     %-8s attention %.6f share %.4f'
                      % (r['edge'], r['mean_attention'], r['attention_share']))
        else:
            print('  cross-modal: absent (no node for the missing modality)')

    kinds = arms['multimodal']['node_kinds']
    rank = dict(multimodal_vs_eeg_only=spearman_shared(
        arms['multimodal']['edges'], arms['eeg_only']['edges'], kinds))
    payload = dict(
        tool='explainable.attention_arms', seed=SEED,
        readout='interpret.patient_attention: last-layer attention, mean over '
                'heads and over the clips of each patient, then mean over the '
                '54 holdout patients',
        caveat='Attention over an absent or zeroed side reflects the bias '
               'terms, not physiology.',
        attention_share_definition='fraction of the arm\'s summed mean '
               'attention over its real off-diagonal edges',
        n_patients=len(arms['multimodal']['patients']),
        patients=arms['multimodal']['patients'],
        arms=arms, rank_comparison=rank)

    out = REPORTS_DIR / ('attention_arms_s%d.json' % SEED)
    out.write_text(json.dumps(payload, indent=2))
    print('\nrank comparison %s: rho %.4f over %d shared edges'
          % ('multimodal vs eeg_only', rank['multimodal_vs_eeg_only']['rho'],
             rank['multimodal_vs_eeg_only']['n_edges']))
    print('wrote %s' % out)
    return 0


if __name__ == '__main__':
    sys.exit(main())
