import argparse
import json
import logging
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

log = logging.getLogger('icare_model.dynamic_hpo')

WORKERS_DEFAULT = 'auto'



class FoldLock:

    def __init__(self, locks_dir, k, name=None):
        self.dir = Path(locks_dir) / (name or ('fold_%d.lock' % int(k)))
        self.k = k
        self._held = False

    def is_active(self):
        return self.dir.exists() and self._owner_alive()

    def _owner_alive(self):
        try:
            raw = (self.dir / 'pid').read_text()
        except FileNotFoundError:
            try:
                age = time.time() - self.dir.stat().st_mtime
            except OSError:
                return False
            return age < 5.0
        except OSError:
            return False
        try:
            pid = int(raw)
        except ValueError:
            return False
        try:
            os.kill(pid, 0)
            return True
        except ProcessLookupError:
            return False
        except PermissionError:
            return True

    def acquire(self):
        if self._held:
            return True
        for attempt in (0, 1):
            try:
                self.dir.mkdir(parents=True)
            except FileExistsError:
                if attempt == 0 and not self._owner_alive():
                    log.info('lock %s: removing stale lock (dead PID)', self.k)
                    shutil.rmtree(self.dir, ignore_errors=True)
                    continue
                return False
            (self.dir / 'pid').write_text(str(os.getpid()))
            self._held = True
            return True
        return False

    def release(self):
        if not self._held:
            return
        shutil.rmtree(self.dir, ignore_errors=True)
        self._held = False



def _study_suffix(include_late=False, edge_feature=False, delta_features=False,
                  tag='', n_splits=10, pos_weight_hpo=False,
                  label_smoothing=False, modality='eeg_ecg'):
    from hpo import _mechanism_suffix, _modality_tag
    return _mechanism_suffix(plan=None, include_late=include_late,
                             edge_feature=edge_feature,
                             delta_features=delta_features,
                             tag=str(tag or '') + _modality_tag(modality),
                             label_smoothing=label_smoothing,
                             pos_weight_hpo=bool(pos_weight_hpo),
                             n_splits=n_splits)


def _self_loop_graphs(n_nodes):
    from run_experiments import _self_loop_graphs as _t
    return _t(n_nodes)


def _open_study(seed, pid_tag, hpo_dir, suffix, modality='eeg_ecg'):
    import optuna
    from optuna.samplers import TPESampler
    from optuna.storages import RDBStorage
    from hpo import cv_db_name, _modality_study_name

    hpo_dir = Path(hpo_dir)
    hpo_dir.mkdir(parents=True, exist_ok=True)
    db_path = hpo_dir / cv_db_name(seed, pid_tag, suffix)
    locks_dir = hpo_dir / 'locks'
    locks_dir.mkdir(parents=True, exist_ok=True)
    init_lock = FoldLock(locks_dir, 'db', name='db_init.lock')
    while not init_lock.acquire():
        time.sleep(0.05)
    try:
        storage = RDBStorage(url='sqlite:///%s' % db_path)
        study = optuna.create_study(
            storage=storage, study_name=_modality_study_name(modality),
            direction='maximize', sampler=TPESampler(seed=seed),
            load_if_exists=True)
    finally:
        init_lock.release()
    return study


TRIAL_LOCK_NAME = 'cv_trial.lock'
TASK_DIRNAME = 'tasks'


def _task_root(hpo_dir):
    return Path(hpo_dir) / TASK_DIRNAME


def _write_json_atomic(path, obj):
    tmp = path.with_name('%s.tmp.%d' % (path.name, os.getpid()))
    tmp.write_text(json.dumps(obj))
    os.replace(tmp, path)


def _read_json(path):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


def _trial_lock(locks_dir):
    return FoldLock(locks_dir, 'cv', name=TRIAL_LOCK_NAME)


def _help_pending_tasks(state, folds, seed, hpo_dir, locks_dir, args, device):
    task_root = _task_root(hpo_dir)
    if not task_root.exists():
        return False
    lock = _trial_lock(locks_dir)
    if not lock.is_active():
        return False
    from hpo import _evaluate_fold, _fold_by_number, _trial_seed

    progressed = False
    for task_dir in sorted(task_root.glob('trial_*')):
        info = _read_json(task_dir / 'params.json')
        if not info:
            continue
        number = int(info['number'])
        for k in folds:
            result = task_dir / ('fold_%d.json' % k)
            if result.exists():
                continue
            if not lock.is_active():
                return progressed
            fold_lock = FoldLock(locks_dir, k)
            if not fold_lock.acquire():
                continue
            try:
                if result.exists():
                    continue
                ei_ew, dl = state.assets(k)
                auc = _evaluate_fold(
                    info['params'], k, state.nfm, _fold_by_number(state.plan, k),
                    ei_ew[0], ei_ew[1], dl, seed, number, device=device,
                    edge_feature=bool(getattr(args, 'edge_feature', False)),
                    label_smoothing=float(getattr(args, 'ls', False)),
                    history_path=result.with_name('fold_%d_history.json' % int(k)))
                _write_json_atomic(result, {
                    'fold': int(k), 'auc': float(auc),
                    'seed': _trial_seed(seed, k, number)})
                progressed = True
                log.info('trial %d fold %d: auc %.4f', number, k, auc)
            finally:
                fold_lock.release()
    return progressed


def _wait_for_folds(task_dir, folds, state, seed, hpo_dir, locks_dir, args,
                    device):
    while True:
        missing = [k for k in folds
                   if not (task_dir / ('fold_%d.json' % k)).exists()]
        if not missing:
            return
        if not _help_pending_tasks(state, folds, seed, hpo_dir, locks_dir,
                                   args, device):
            time.sleep(0.2)


def _run_owned_trial(study, state, folds, seed, hpo_dir, locks_dir, args,
                     device):
    import numpy as np
    import optuna
    from hpo import _trial_seed, build_trial_config

    number = len(study.trials)
    study.sampler = optuna.samplers.TPESampler(
        seed=_trial_seed(seed, 0, number))
    trial = study.ask()
    build_trial_config(trial, pos_weight_hpo=bool(
        getattr(args, 'pos_weight_hpo', False)))
    task_dir = _task_root(hpo_dir) / ('trial_%d' % trial.number)
    task_dir.mkdir(parents=True, exist_ok=True)
    _write_json_atomic(task_dir / 'params.json',
                       {'number': int(trial.number),
                        'params': dict(trial.params)})
    try:
        _wait_for_folds(task_dir, folds, state, seed, hpo_dir, locks_dir,
                        args, device)
        aucs = [float(_read_json(task_dir / ('fold_%d.json' % k))['auc'])
                for k in folds]
        mean = float(np.mean(aucs))
        trial.set_user_attr('std_auc', float(np.std(aucs)))
        trial.set_user_attr('fold_aucs', aucs)
        trial.set_user_attr('fold_numbers', list(folds))
        trial.set_user_attr('sampler_seed', _trial_seed(seed, 0, trial.number))
        study.tell(trial, mean)
        log.info('trial %d: fold-mean %.4f +/- %.4f (%d folds)',
                 trial.number, mean, float(np.std(aucs)), len(aucs))
    finally:
        _preserve_histories(task_dir)
        shutil.rmtree(task_dir, ignore_errors=True)
    return mean


def _preserve_histories(task_dir):
    task_dir = Path(task_dir)
    hist_dir = task_dir.parents[2] / 'reports' / 'histories'
    copied = []
    for h in sorted(task_dir.glob('fold_*_history.json')):
        hist_dir.mkdir(parents=True, exist_ok=True)
        target = hist_dir / ('trial_%s_%s' % (task_dir.name.split('_')[-1], h.name))
        try:
            shutil.copy2(h, target)
            copied.append(target)
        except OSError:
            pass
    return copied


class FoldState:

    def __init__(self, nfm, plan, store, modality, keep=2, mlp_control=None):
        self.nfm = nfm
        self.plan = plan
        self.store = store
        self.modality = modality
        self.keep = keep
        self.mlp_control = mlp_control
        self._cache = {}

    def assets(self, k):
        if k not in self._cache:
            if len(self._cache) >= self.keep:
                self._cache.pop(next(iter(self._cache)))
            import numpy as np
            from train import build_gat_data_list
            if getattr(self.mlp_control, 'mlp_control', False):
                idx = np.arange(self.nfm.n_nodes)
                ei, ew = _self_loop_graphs(self.nfm.n_nodes)
                dl = build_gat_data_list(self.nfm, ei, ew)
                self._cache[k] = ((ei, ew), dl)
                return self._cache[k]
            from hpo import DEFAULT_TOPOLOGY
            from graph.fold_graphs import (aggregate_fold_te, graph_for,
                                           node_indices)
            idx = node_indices(self.modality)
            te = aggregate_fold_te(self.store, self.plan, k)[np.ix_(idx, idx)]
            ei, ew = graph_for(te, dict(DEFAULT_TOPOLOGY), len(idx))
            dl = build_gat_data_list(self.nfm, ei, ew)
            self._cache[k] = ((ei, ew), dl)
            log.info('fold %d: graph + data list built (%d cached)',
                     k, len(self._cache))
        return self._cache[k]


def worker_loop(plan, nfm, store, args, device):
    from graph.fold_graphs import _pids_tag, plan_patients

    suffix = _study_suffix(include_late=bool(args.late_window),
                           edge_feature=bool(args.edge_feature),
                           delta_features=bool(args.delta_features),
                           tag=('_mlp' if getattr(args, 'mlp_control',
                                                 False) else ''),
                           n_splits=plan.n_splits,
                           pos_weight_hpo=bool(getattr(
                               args, 'pos_weight_hpo', False)),
                           label_smoothing=bool(getattr(args, 'ls', False)),
                           modality=getattr(args, 'modality', 'eeg_ecg'))
    pid_tag = _pids_tag(plan_patients(plan))
    selected = sorted(f.number for f in plan.folds)
    folds = selected if not args.folds \
        else [k for k in selected if k in args.folds]
    if not folds:
        raise SystemExit('no folds selected (folds=%r)' % (args.folds,))

    state = FoldState(nfm, plan, store, args.modality,
                      mlp_control=args if getattr(args, 'mlp_control', False)
                      else None)
    locks_dir = Path(args.hpo_dir) / 'locks'
    locks_dir.mkdir(parents=True, exist_ok=True)
    task_root = _task_root(args.hpo_dir)
    study = _open_study(args.seed, pid_tag, args.hpo_dir, suffix,
                        modality=getattr(args, 'modality', 'eeg_ecg'))

    idle_rounds = 0
    while True:
        trial_lock = _trial_lock(locks_dir)
        if len(study.trials) >= args.trials and not trial_lock.is_active():
            break
        progressed = _help_pending_tasks(state, folds, args.seed,
                                          args.hpo_dir, locks_dir, args,
                                          device)
        if len(study.trials) >= args.trials and not trial_lock.is_active():
            break
        if trial_lock.acquire():
            try:
                study = _open_study(args.seed, pid_tag, args.hpo_dir, suffix,
                                    modality=getattr(args, 'modality',
                                                     'eeg_ecg'))
                if len(study.trials) < args.trials:
                    _run_owned_trial(study, state, folds, args.seed,
                                     args.hpo_dir, locks_dir, args, device)
                    progressed = True
            finally:
                trial_lock.release()
        if progressed:
            idle_rounds = 0
            continue
        idle_rounds += 1
        if idle_rounds > 600:
            raise SystemExit('no HPO progress for 600 idle rounds (locks in '
                             '%s, tasks in %s)' % (locks_dir, task_root))
        time.sleep(0.2)
    log.info('worker slot %d: CV study at budget (%d trials)',
             args.worker_slot, len(study.trials))



def _nvidia_gpu_count():
    try:
        out = subprocess.run(
            ['nvidia-smi', '--query-gpu=index', '--format=csv,noheader'],
            capture_output=True, text=True, timeout=15).stdout
        return len([ln for ln in out.splitlines() if ln.strip()])
    except Exception:
        return 0


def _ram_gb():
    try:
        with open('/proc/meminfo') as fh:
            for line in fh:
                if line.startswith('MemTotal'):
                    return int(line.split()[1]) // 1048576
    except OSError:
        pass
    return 8


def plan_workers(workers):
    if workers not in ('auto', '0', 0, None):
        n = int(workers)
        if n < 1:
            raise SystemExit('--workers must be >= 1 (or auto)')
        return n
    gpus = max(1, _nvidia_gpu_count())
    ram_budget = max(1, (_ram_gb() - 4) // 4)
    return max(1, min(ram_budget, max(2, gpus)))


def _parse_folds(spec):
    if not spec:
        return None
    out = set()
    for part in spec.split(','):
        part = part.strip()
        if '-' in part:
            a, b = part.split('-')
            out.update(range(int(a), int(b) + 1))
        else:
            out.add(int(part))
    return out


def _python():
    here = Path(__file__).resolve().parent
    repo_root = here.parents[1]
    for cand in (repo_root / '.venv/Scripts/python.exe',
                 repo_root / '.venv/bin/python'):
        if cand.exists():
            return str(cand)
    return sys.executable


def _build_plan(args):
    import pandas as pd
    from cv import build_plan, load_patient_outcomes
    from graph.fold_graphs import plan_patients
    md = load_patient_outcomes()
    if args.smoke or args.limit >= 20:
        limit = args.limit if args.limit >= 20 else 40
        half = limit // 2
        good = md[md['outcome_label'] == 0].iloc[:half]
        poor = md[md['outcome_label'] == 1].iloc[:half]
        plan = build_plan(pd.concat([good, poor]), n_splits=3)
        log.info('smoke plan: %d balanced patients (%d folds + holdout)',
                 len(plan_patients(plan)), len(plan.folds))
    else:
        n_splits = getattr(args, 'n_folds', 10)
        plan = build_plan(md, n_splits=n_splits)
        log.info('full plan: holdout %d + pool %d (%d folds)%s',
                 len(plan.test_patients), len(plan.cv_pool_patients),
                 len(plan.folds),
                 '' if n_splits == 10 else ' [T7 f8 geometry]')
    return plan


def run_coordinator(args):
    import features.parquet_loader as pl  # noqa: F401
    from graph.fold_graphs import _pids_tag, plan_patients
    from hpo import _print_summary, summarize

    plan = _build_plan(args)
    n_workers = plan_workers(args.workers)
    gpus = _nvidia_gpu_count()
    log.info('dynamic HPO coordinator: %d worker(s), %d trial(s) x all folds, '
             'gpus=%d', n_workers, args.trials, gpus)

    children = []
    for slot in range(n_workers):
        cmd = [_python(), str(Path(__file__).resolve()),
               '--worker-slot', str(slot), '--workers', str(n_workers)] \
            + _shared_argv(args)
        env = dict(os.environ)
        env.pop('CUDA_VISIBLE_DEVICES', None)
        if gpus:
            env['CUDA_VISIBLE_DEVICES'] = str(slot % gpus)
        logfile = (Path(args.hpo_dir).parent.parent / 'logs'
                   / ('dynamic_hpo_w%d_%s.log'
                      % (slot, time.strftime('%Y%m%d_%H%M%S'))))
        logfile.parent.mkdir(parents=True, exist_ok=True)
        fh = logfile.open('ab')
        children.append(subprocess.Popen(
            cmd, env=env, stdout=fh, stderr=subprocess.STDOUT,
            cwd=str(Path(__file__).resolve().parent)))
    failures = []
    for slot, proc in enumerate(children):
        rc = proc.wait()
        if rc != 0:
            log.error('worker slot %d FAILED (exit %d); respawning', slot, rc)
            cmd = [_python(), str(Path(__file__).resolve()),
                   '--worker-slot', str(slot), '--workers', str(n_workers)]                 + _shared_argv(args)
            env = dict(os.environ)
            env.pop('CUDA_VISIBLE_DEVICES', None)
            if gpus:
                env['CUDA_VISIBLE_DEVICES'] = str(slot % gpus)
            logfile = (Path(args.hpo_dir).parent.parent / 'logs'
                       / ('dynamic_hpo_w%d_%s.log'
                          % (slot, time.strftime('%Y%m%d_%H%M%S'))))
            fh = logfile.open('ab')
            children[slot] = subprocess.Popen(
                cmd, env=env, stdout=fh, stderr=subprocess.STDOUT,
                cwd=str(Path(__file__).resolve().parent))
            spawn_fails = 0
            while True:
                resc = children[slot].wait()
                if resc == 0:
                    break
                spawn_fails += 1
                if spawn_fails >= 3:
                    failures.append((slot, resc))
                    log.error('worker slot %d FAILED 3x (exit %d)', slot, resc)
                    break
                log.error('worker slot %d respawn FAILED (exit %d); retry %d',
                          slot, resc, spawn_fails)
    if failures:
        raise SystemExit('dynamic HPO workers failed: %r' % (failures,))

    pid_tag = _pids_tag(plan_patients(plan))
    summary = summarize(hpo_dir=args.hpo_dir, seed=args.seed,
                        pid_tag=pid_tag, search='optuna',
                        include_late=bool(args.late_window),
                        delta_features=bool(args.delta_features),
                        tag=('_mlp' if getattr(args, 'mlp_control', False) else ''),
                        n_splits=getattr(args, 'n_folds', 10),
                        modality=getattr(args, 'modality', 'eeg_ecg'))
    _print_summary(summary)
    return summary


def _shared_argv(args):
    forwarded = []
    if args.limit:
        forwarded += ['--limit', str(args.limit)]
    if args.smoke:
        forwarded.append('--smoke')
    if args.late_window:
        forwarded.append('--late-window')
    if args.edge_feature:
        forwarded.append('--edge-feature')
    if args.delta_features:
        forwarded.append('--delta-features')
    if getattr(args, 'mlp_control', False):
        forwarded.append('--mlp-control')
    if getattr(args, 'pos_weight_hpo', False):
        forwarded.append('--pos-weight-hpo')
    if getattr(args, 'long_epochs', False):
        forwarded.append('--long-epochs')
    if args.modality != 'eeg_ecg':
        forwarded += ['--modality', args.modality]
    if args.seed != 42:
        forwarded += ['--seed', str(args.seed)]
    if args.n_folds != 10:
        forwarded += ['--n-folds', str(args.n_folds)]
    if args.folds:
        forwarded += ['--folds', ','.join(str(k) for k in sorted(args.folds))]
    forwarded += ['--trials', str(args.trials)]
    forwarded += ['--hpo-dir', str(args.hpo_dir)]
    return forwarded



def _parse_args(argv=None):
    from paths import HPO_DIR
    ap = argparse.ArgumentParser(
        description='Dynamic fold-stealing Optuna HPO (default coordinator; '
                    '--worker-slot runs one pool member)')
    ap.add_argument('--trials', type=int, default=50,
                    help='completed trial budget for the single fold-mean '
                         'study (default 50; each trial trains all folds)')
    ap.add_argument('--folds', default=None,
                    help='fold range, e.g. "1-3" / "1,3,5" (default: all)')
    ap.add_argument('--workers', default=WORKERS_DEFAULT,
                    help='pool size (default auto = RAM/GPU policy); '
                         'worker slots are spawned internally')
    ap.add_argument('--modality', default='eeg_ecg',
                    help='training modality for the trials')
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--limit', type=int, default=0,
                    help='smoke: balanced mini-plan over N patients (>=20)')
    ap.add_argument('--smoke', action='store_true')
    ap.add_argument('--late-window', action='store_true',
                    help='search the union objective (_late salt)')
    ap.add_argument('--edge-feature', action='store_true',
                    help='tier-2 mechanism salt (_ef)')
    ap.add_argument('--delta-features', action='store_true',
                    help='tier-3 mechanism salt (_delta); requires '
                         '--late-window')
    ap.add_argument('--mlp-control', action='store_true',
                    help='GAT ablation WITHOUT a graph: self-loops only '
                         '(per-node MLP); study DBs carry the _mlp salt '
                         'like the static path')
    ap.add_argument('--pos-weight-hpo', action='store_true',
                    help='explore pos_weight in {1, 2, 3} (weighted BCE); '
                         'study salt _pw')
    ap.add_argument('--ls', action='store_true',
                    help='label smoothing alpha=0.1 on the trial refits '
                         '(clip BCE); study salt _ls; sanctioned mechanism '
                         'as adopted add-on')
    ap.add_argument('--swa', action='store_true',
                    dest='swa_refits', help=argparse.SUPPRESS)
    ap.add_argument('--dropedge', action='store_true',
                    dest='dropedge_refits', help=argparse.SUPPRESS)
    ap.add_argument('--sym-edges', action='store_true',
                    dest='sym_edges_refits', help=argparse.SUPPRESS)
    ap.add_argument('--focal', action='store_true',
                    dest='focal_refits', help=argparse.SUPPRESS)
    ap.add_argument('--long-epochs', action='store_true',
                    help='refit-only tier: HPO untouched, accepted here so '
                         'the coordinator/worker invocation shape stays '
                         'uniform (the refit replay reads epochs=400).')
    ap.add_argument('--n-folds', type=int, default=10,
                    help='CV fold count for the full-plan search: 10 is the '
                         'canonical THESIS plan (default). 8 is the T7 '
                         'iteration geometry (study DBs salted _f8, the '
                         'pass-geometry namespace); smoke stays 3-fold.')
    ap.add_argument('--device', default='auto', choices=('auto', 'cpu', 'cuda'))
    ap.add_argument('--worker-slot', type=int, default=-1,
                    help='INTERNAL: run one worker of the pool and exit')
    ap.add_argument('--visible-gpus', default=None,
                    help='INTERNAL: coordinator-provided GPU index '
                         '(informational; CUDA_VISIBLE_DEVICES governs)')
    ap.add_argument('--hpo-dir', default=str(HPO_DIR),
                    help='study dir override (tests)')
    args = ap.parse_args(argv)
    if args.delta_features and not args.late_window:
        raise SystemExit('--delta-features requires --late-window')
    args.folds = _parse_folds(args.folds)
    return args


def main(argv=None):
    args = _parse_args(argv)
    logging.basicConfig(level=logging.INFO, format='%(message)s')
    if '--topology-hpo' in sys.argv:
        raise SystemExit('--topology-hpo stays on the static shard path '
                         '(the dynamic path sweeps the fixed '
                         'DEFAULT_TOPOLOGY only)')

    if args.worker_slot >= 0:
        _run_worker_slot(args)
    else:
        run_coordinator(args)
    return 0


def _run_worker_slot(args):
    from train import _resolve_device
    device = None if args.device == 'auto' else _resolve_device(args.device)
    plan = _build_plan(args)

    import features.parquet_loader as pl
    from features.node_features import build_training_nfm
    from graph.fold_graphs import plan_patients, precompute_plan_te

    sub = pl.load_features(strict=not (args.smoke or args.limit >= 20))
    sub = sub[sub['Patient_ID'].isin(plan_patients(plan))]
    nfm = build_training_nfm(sub, args.modality,
                             include_late=args.late_window,
                             validity=pl.load_validity(),
                             delta_features=bool(args.delta_features))
    store = precompute_plan_te(plan, jobs=4)
    worker_loop(plan, nfm, store, args, device)


if __name__ == '__main__':
    sys.exit(main())
