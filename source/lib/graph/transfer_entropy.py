import hashlib
import json
import logging
import multiprocessing as _mp  # noqa: F401
import os
import tempfile
import time
from pathlib import Path

import numpy as np

from paths import CONNECTIVITY_DIR, PROCESSED_DIR, PROJECT_ROOT, ensure_dirs

log = logging.getLogger('icare_model.transfer_entropy')

DEFAULT_TE_PARAMS = {'q': 3, 'stride': 4}
_MAX_HIST_CELLS = 1 << 20

_TE_ALGO_VERSION = 'masked-segments-multiwindow-v3-skip-degenerate'


def _active_signal_dir():
    env = os.environ.get('ICARE_SIGNAL_DIR')
    if env:
        root = Path(env).expanduser()
        if not root.is_absolute():
            root = PROJECT_ROOT / root
        return root.resolve()
    return Path(PROCESSED_DIR)


def _source_salt():
    env_dir = os.environ.get('ICARE_SIGNAL_DIR')
    env_src = os.environ.get('ICARE_SIGNAL_SOURCE')
    if not env_dir and not env_src:
        return ''
    if env_src and env_src != 'legacy' and not env_dir:
        raise ValueError(
            'ICARE_SIGNAL_SOURCE=%r requires ICARE_SIGNAL_DIR' % env_src
        )
    label = env_src or 'custom'
    digest = hashlib.sha256(str(_active_signal_dir()).encode()).hexdigest()[:8]
    return f'|src={label}:{digest}'


def te_cache_tag(params):
    cfg = json.dumps(params, sort_keys=True)
    return hashlib.md5(
        (cfg + '|' + _TE_ALGO_VERSION + _source_salt()).encode()
    ).hexdigest()[:8]


def te_xy(x, y, q=3, k=1, l=1, eps=1e-12):
    x = np.asarray(x, dtype=np.float64).ravel()
    y = np.asarray(y, dtype=np.float64).ravel()
    n = len(x)
    if len(y) != n or n < 16:
        return 0.0
    if k < 1 or l < 1 or q * q ** (k + l) > _MAX_HIST_CELLS:
        return 0.0
    t0 = max(k, l) - 1
    if n - 2 < t0:
        return 0.0
    t = np.arange(t0, n - 1)

    def _bin(v):
        edges = np.percentile(v, np.linspace(0, 100, q + 1))
        edges[0] -= 1.0
        edges[-1] += 1.0
        return np.clip(np.digitize(v, edges) - 1, 0, q - 1)

    def _sym(series, depth):
        out = np.zeros(len(t), dtype=np.int64)
        for r in range(depth):
            out += _bin(series[t - r]) * (q ** r)
        return out

    dx, dy = _sym(x, k), _sym(y, l)
    dy_fut = _bin(y[t + 1])

    p, _ = np.histogramdd((dy_fut, dy, dx), bins=(q, q ** l, q ** k))
    p = p / p.sum()

    p_yf_yp = p.sum(axis=2)
    p_yp = p_yf_yp.sum(axis=0, keepdims=True)
    h_cond_y = -np.sum(p_yf_yp * np.log2(p_yf_yp / (p_yp + eps) + eps))

    p_yp_xp = p.sum(axis=0, keepdims=True)
    h_cond_both = -np.sum(p * np.log2(p / (p_yp_xp + eps) + eps))

    te = h_cond_y - h_cond_both
    return float(max(te, 0.0))


def te_pair_masked(x, y, m, q=3, k=1, l=1, min_run=16):
    x = np.asarray(x, dtype=np.float64).ravel()
    y = np.asarray(y, dtype=np.float64).ravel()
    m = np.asarray(m, dtype=bool).ravel()
    if m.shape != x.shape or len(x) != len(y):
        raise ValueError('x, y and mask must share the same 1-D length')
    if not m.any():
        return 0.0

    valid = m
    runs = np.flatnonzero(np.diff(np.concatenate(([False], valid, [False]))))
    total = 0.0
    weight = 0
    for s, e in zip(runs[0::2], runs[1::2]):
        run_len = e - s
        if run_len < min_run:
            continue
        total += run_len * te_xy(x[s:e], y[s:e], q=q, k=k, l=l)
        weight += run_len
    return float(total / weight) if weight else 0.0



def _snapshot_file(patient_id, params):
    return CONNECTIVITY_DIR / f'te_{patient_id}_{te_cache_tag(params)}.npz'


def load_npz_channels(patient_id, processed_dir=PROCESSED_DIR, suffix=''):
    npz_path = Path(processed_dir) / f'ICARE_{patient_id}{suffix}.npz'
    if not npz_path.exists():
        raise FileNotFoundError(f'Processed signal not found for {patient_id}: {npz_path}')
    with np.load(npz_path) as d:
        eeg = d['eeg_clean']
        ecg = d['ecg_clean'][0:1]
        channels = d['channel_names']
    return np.concatenate([eeg, ecg], axis=0), channels


def load_npz_mask(patient_id, processed_dir=PROCESSED_DIR, suffix=''):
    npz_path = Path(processed_dir) / f'ICARE_{patient_id}{suffix}.npz'
    if not npz_path.exists():
        raise FileNotFoundError(f'Processed signal not found for {patient_id}: {npz_path}')
    with np.load(npz_path) as d:
        return np.asarray(d['missing_mask'], dtype=bool)


def _window_te(patient_id, params, suffix=''):
    stride = params['stride']
    root = _active_signal_dir()
    signals, _ = load_npz_channels(patient_id, root, suffix=suffix)
    mask = load_npz_mask(patient_id, root, suffix=suffix)
    sub = signals[:, ::stride]
    msk = mask[:, ::stride]

    n_ch = sub.shape[0]
    te_mat = np.zeros((n_ch, n_ch), dtype=np.float32)
    for i in range(n_ch):
        for j in range(n_ch):
            if i == j:
                continue
            te_mat[i, j] = te_pair_masked(
                sub[i], sub[j], msk[i] & msk[j], q=params['q']
            )
    return te_mat


def _write_cache_atomic(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f'.{path.name}.', suffix='.tmp',
                                    dir=str(path.parent))
    try:
        with os.fdopen(fd, 'wb') as fh:
            np.savez_compressed(fh, **payload)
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


def _patient_te(patient_id, params):
    out_file = _snapshot_file(patient_id, params)
    if out_file.exists():
        with np.load(out_file) as d:
            return patient_id, d['te']

    root = _active_signal_dir()
    mats, kept = [], []
    for suffix in ('', '_late'):
        if suffix and not (root / f'ICARE_{patient_id}_late.npz').exists():
            continue
        signals, _ = load_npz_channels(patient_id, root, suffix=suffix)
        if np.all(signals[:19].std(axis=1) < 1e-12):
            continue
        mats.append(_window_te(patient_id, params, suffix=suffix))
        kept.append(suffix.lstrip('_') or 'early')
    te_mat = (np.mean(mats, axis=0) if mats
              else np.zeros((20, 20), dtype=np.float32)).astype(np.float32)

    _write_cache_atomic(out_file, {
        'te': te_mat,
        'params': np.array([json.dumps(params)]),
        'windows': np.array(kept),
        'source_dir': np.array([str(root)]),
    })
    return patient_id, te_mat


def _compute_one(args):
    pid, params = args
    return _patient_te(pid, params)


def precompute_te(patient_ids, params=None, jobs=8, force=False):
    ensure_dirs()
    params = params or dict(DEFAULT_TE_PARAMS)

    todo = []
    for pid in sorted(patient_ids):
        out_file = _snapshot_file(pid, params)
        if force or not out_file.exists():
            todo.append(pid)
    log.info('TE precompute: %d pending, %d cached.', len(todo), len(patient_ids) - len(todo))

    if todo:
        worker_count = max(1, min(int(jobs), len(todo)))
        log.info(
            'TE precompute starting: %d patients across %d worker(s). '
            'A patient is marked complete only after its full 20x20 matrix is cached.',
            len(todo), worker_count,
        )
        ctx = _mp.get_context('spawn')
        tasks = [(pid, params) for pid in todo]
        completed = 0
        started = time.perf_counter()
        with ctx.Pool(processes=worker_count) as pool:
            results = pool.imap_unordered(_compute_one, tasks, chunksize=1)
            while completed < len(todo):
                try:
                    patient_id, _matrix = results.next(timeout=30)
                except _mp.TimeoutError:
                    elapsed = time.perf_counter() - started
                    log.info(
                        'TE is still running: %d/%d patient matrices complete; '
                        'no worker has finished its next patient yet (elapsed %.1fs).',
                        completed, len(todo), elapsed,
                    )
                    continue

                completed += 1
                elapsed = time.perf_counter() - started
                rate = completed / elapsed if elapsed > 0 else 0.0
                remaining = (len(todo) - completed) / rate if rate > 0 else float('inf')
                log.info(
                    'TE progress: %d/%d patients (%.1f%%) | last=%s | elapsed=%.1fs | ETA~%.1f min',
                    completed,
                    len(todo),
                    100.0 * completed / len(todo),
                    patient_id,
                    elapsed,
                    remaining / 60.0,
                )
        log.info('TE precompute finished: %d patient matrices in %.1f seconds.',
                 completed, time.perf_counter() - started)
    else:
        log.info('TE precompute skipped: every patient matrix is already cached.')
    return {pid: _load_te(pid, params) for pid in patient_ids}


def _load_te(patient_id, params):
    out_file = _snapshot_file(patient_id, params)
    with np.load(out_file) as d:
        return d['te'].astype(np.float32)


def load_windows(patient_id, params=None):
    out_file = _snapshot_file(patient_id, params or dict(DEFAULT_TE_PARAMS))
    with np.load(out_file) as d:
        return [str(w) for w in d['windows']]


class TransferEntropyStore:

    def __init__(self, params=None):
        self.params = params or dict(DEFAULT_TE_PARAMS)
        self._cache = {}

    def __getitem__(self, patient_id):
        if patient_id not in self._cache:
            self._cache[patient_id] = _load_te(patient_id, self.params)
        return self._cache[patient_id]

    def precompute(self, patient_ids, jobs=8, force=False):
        precompute_te(patient_ids, params=self.params, jobs=jobs, force=force)
        return self

    def aggregate(self, patient_ids):
        mats = [self[pid] for pid in patient_ids]
        return np.mean(mats, axis=0).astype(np.float32)