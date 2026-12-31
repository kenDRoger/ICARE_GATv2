import hashlib
import json
import os
import tempfile
from pathlib import Path
import numpy as np

TARGET_FS = 256
REQUIRED_SECONDS = 10 * 60
EXPECTED_SAMPLES = TARGET_FS * REQUIRED_SECONDS

VERSION = 'approach-b-v1'
POLICY = 'qc-v0.1-proposed'
class IntegrityError(ValueError):
    pass
CHANNELS = 'Fp1 Fp2 F3 F4 C3 C4 P3 P4 O1 O2 F7 F8 T3 T4 T5 T6 Fz Cz Pz ECG'.split()

def mask_counts(mask, shape=None):
    if mask.ndim != 2 or not mask.size or (shape is not None and mask.shape != shape) or not np.isin(mask, [0, 1]).all():
        raise ValueError('invalid_acquisition_mask')
    total = int(mask.size)
    missing = total - int(np.count_nonzero(mask))
    return {'total': total, 'missing': missing, 'fraction': missing / total}

def eligible(mask, shape=None):
    c = mask_counts(mask, shape)
    return 10*c['missing'] <= 3*c['total']

def validate_pair(eeg, ecg, names):
    if not np.isfinite(eeg.fs) or eeg.fs <= 0 or eeg.fs != ecg.fs:
        raise ValueError('source_sampling_rate_mismatch')
    for r in (eeg, ecg):
        if r.p_signal.ndim != 2 or r.p_signal.shape != (r.sig_len, len(r.sig_name)):
            raise ValueError('source_shape_mismatch')
    if eeg.sig_len != ecg.sig_len or not ecg.sig_name:
        raise ValueError('source_length_or_channel_mismatch')
    if any(eeg.sig_name.count(ch) != 1 for ch in names):
        raise ValueError('missing_or_duplicate_standard_EEG_channel')
    if not ecg.sig_name[0].upper().startswith(('ECG', 'EKG')):
        raise ValueError('first_source_channel_not_ECG')
    if eeg.comments != ecg.comments:
        raise ValueError('source_timing_comments_mismatch')
    return [eeg.sig_name.index(ch) for ch in names]

def validate_arrays(a, label):
    keys = {'eeg_clean','ecg_clean','missing_mask','channel_names','sampling_rate','outcome_label'}
    if set(a) != keys: raise ValueError('NPZ_schema')
    for k, shape in [('eeg_clean',(19,EXPECTED_SAMPLES)),('ecg_clean',(1,EXPECTED_SAMPLES)),('missing_mask',(20,EXPECTED_SAMPLES))]:
        if a[k].shape != shape or not np.isfinite(a[k]).all(): raise ValueError('invalid_'+k)
    mask_counts(a['missing_mask'], (20,EXPECTED_SAMPLES))
    if a['channel_names'].tolist() != CHANNELS or a['sampling_rate'].tolist() != [TARGET_FS]: raise ValueError('channel_or_rate_mismatch')
    if label not in (0,1) or a['outcome_label'].tolist() != [label]: raise ValueError('label_mismatch')

def validate_quality(q):
    try:
        for field in ('EEG_missing_ratio','ECG_missing_ratio'):
            value=q[field]
            if not np.isfinite(value) or not 0<=value<=1: raise ValueError(field)
        if len(q['std'])!=19 or not np.isfinite(q['std']).all() or min(q['std'])<0: raise ValueError('std')
        if type(q['numerical_rank']) is not int or not 0<=q['numerical_rank']<=19: raise ValueError('rank')
        if not np.isfinite(q['effective_rank']) or not 0<=q['effective_rank']<=19.0000000001: raise ValueError('effective_rank')
        if q['signal_qc_status'] not in ('candidate','review_required','unusable_signal'): raise ValueError('status')
        if set(q['reason_codes'])-{'complete_B_temporal_degeneration','partial_B_temporal_degeneration','B_channel_redundancy'}: raise ValueError('reason')
        if set(q['diagnostic_warnings'])-{'high_ECG_missingness_provisional_gt_30_percent'}: raise ValueError('warning')
        if q['ICA_comparison']!='not_performed': raise ValueError('unexpected_ICA')
        expected='unusable_signal' if len(q['negligible_channels'])==19 else ('review_required' if q['negligible_channels'] or q['near_pairs'] else 'candidate')
        if q['signal_qc_status']!=expected: raise ValueError('contradictory_status')
    except (KeyError,TypeError,ValueError) as exc:
        raise IntegrityError('invalid_QC_evidence: '+str(exc)) from exc

def signal_quality(eeg, mask):
    if eeg.shape != (19,EXPECTED_SAMPLES) or not np.isfinite(eeg).all():
        raise ValueError(f'invalid_EEG: expected (19, {EXPECTED_SAMPLES}), received {eeg.shape}')
    mask_counts(mask,(20,EXPECTED_SAMPLES))
    std = eeg.std(axis=1)
    negligible = np.flatnonzero(std < 1e-6).tolist()
    centered = eeg-eeg.mean(axis=1,keepdims=True)
    s = np.linalg.svd(centered,compute_uv=False)
    tol = max(centered.shape)*np.finfo(centered.dtype).eps*s[0]
    rank = int((s>tol).sum())
    energy=s*s; weights=energy/energy.sum() if energy.sum() else np.zeros_like(energy)
    positive=weights[weights>0]
    effective=float(np.exp(-np.sum(positive*np.log(positive)))) if len(positive) else 0.0
    live=np.flatnonzero(std>0)
    pairs=[]
    if len(live)>1:
        corr=np.corrcoef(eeg[live])
        pairs=[{'channels':[CHANNELS[live[i]],CHANNELS[live[j]]],'r':float(corr[i,j])}
               for i in range(len(live)) for j in range(i+1,len(live)) if abs(corr[i,j])>0.9999]
    reasons=[]
    if len(negligible)==19: reasons.append('complete_B_temporal_degeneration')
    elif negligible: reasons.append('partial_B_temporal_degeneration')
    if pairs: reasons.append('B_channel_redundancy')
    status='unusable_signal' if len(negligible)==19 else ('review_required' if reasons else 'candidate')
    ecg=mask_counts(mask[19:])['fraction']
    return dict(signal_qc_status=status,reason_codes=reasons,std=std.tolist(),negligible_channels=[CHANNELS[i] for i in negligible],
        near_pairs=pairs,numerical_rank=rank,effective_rank=effective,rank_tolerance=float(tol),
        EEG_missing_ratio=mask_counts(mask[:19])['fraction'],ECG_missing_ratio=ecg,
        diagnostic_warnings=['high_ECG_missingness_provisional_gt_30_percent'] if ecg>.30 else [],
        artifact_status='unresolved',downstream_permission='candidate_pending_policy_approval' if status=='candidate' else 'hold_pending_review',
        ECG_downstream_permission='pending_modality_specific_review' if ecg>.30 else ('candidate_pending_policy_approval' if status=='candidate' else 'hold_pending_review'),
        ICA_comparison='not_performed',preprocessing_version=VERSION,policy_version=POLICY,
        threshold_provenance='provisional engineering diagnostics: std<1e-6, abs(r)>0.9999; no clinical effective-rank cutoff')

def sha(path):
    with open(path,'rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()

def publish(path, writer):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    fd,temp=tempfile.mkstemp(prefix='.staging-',dir=path.parent)
    os.close(fd)
    try:
        writer(Path(temp))
        os.link(temp,path)
    finally:
        Path(temp).unlink(missing_ok=True)

def publish_json(path,value):
    publish(path,lambda p:p.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n',encoding='utf-8'))

def save_output(path, arrays, label):
    try:
        validate_arrays(arrays,label)
    except ValueError as exc:
        raise IntegrityError(str(exc)) from exc
    def write(p):
        with p.open('wb') as f:
            np.savez_compressed(f,**arrays); f.flush();os.fsync(f.fileno())
        with np.load(p,allow_pickle=False) as z:
            reloaded={k:z[k] for k in z.files}
            try:
                validate_arrays(reloaded,label)
                if any(not np.array_equal(reloaded[k],arrays[k]) for k in arrays): raise ValueError('NPZ_roundtrip_mismatch')
            except ValueError as exc:
                raise IntegrityError(str(exc)) from exc
    publish(path,write)
    return sha(path)

def dataset_manifest(root):
    root=Path(root)
    entries=[json.loads(p.read_text()) for p in sorted((root/'attempts').glob('*.json'))]
    seen=set()
    for e in entries:
        key=(e['patient_id'],e['window'])
        if key in seen or e['window'] not in ('early','late'):
            raise ValueError('manifest_identity_error')
        seen.add(key)
        if e['integrity_status']=='passed':
            validate_quality(e)
            if not e.get('source') or e['selection_status']!='selected':
                raise ValueError('manifest_provenance_error')
            path=Path(e['output'])
            if sha(path)!=e['output_sha256']: raise ValueError('manifest_output_hash_mismatch')
            sidecar=json.loads((root/'qc'/(path.name+'.json')).read_text())
            if sidecar != e: raise ValueError('manifest_sidecar_mismatch')
            if e['signal_qc_status'] not in ('candidate','review_required','unusable_signal'):
                raise ValueError('unknown_signal_status')
    by_patient={}
    for e in entries:
        if e.get('source'):
            identity=tuple(e['source'].get(k) for k in ['eeg','ecg','start','end','fs'])
            by_patient.setdefault((e['patient_id'],identity),[]).append(e)
    for values in by_patient.values():
        if len({v['window'] for v in values})>1:
            for v in values: v['temporal_warnings']=['identical_selected_early_late_identity_no_independent_temporal_inference']
    import uuid
    path=root/('manifest_'+uuid.uuid4().hex+'.json')
    publish_json(path,dict(preprocessing_version=VERSION,policy_version=POLICY,attempts=entries))
    return path
