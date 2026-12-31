import dataclasses
from pathlib import Path

import numpy as np
import optuna
import pandas as pd
from optuna.samplers import TPESampler

from models.rf_baseline import RfBaseline
from paths import HPO_DIR
from utils import compute_metrics, patient_level_probs, save_json

try:
    from hpo import CV_FOLDS_DEFAULT, CV_TRIALS_DEFAULT
    BUDGET_SOURCE = 'hpo.CV_TRIALS_DEFAULT / hpo.CV_FOLDS_DEFAULT'
except Exception:  # pragma: no cover
    CV_TRIALS_DEFAULT, CV_FOLDS_DEFAULT = 50, 10
    BUDGET_SOURCE = ('local constant: hpo is not importable in this '
                     'environment; 50 trials x 10 folds is the GAT budget')

SEED = 42
N_TRIALS = CV_TRIALS_DEFAULT
N_FOLDS = CV_FOLDS_DEFAULT
N_JOBS = 6
TARGET_FPR = 0.05
STUDY_NAME = 'rf_cv'

UNTUNED_FALLBACK = {'holdout_auc': 0.7926, 'cv_mean_auc': 0.6537}
UNTUNED_SOURCE = ('results/reports/holdout_rf_eeg_ecg_s42.json (holdout), '
                  'results/reports/cv_rf_eeg_ecg_s42.json (10-fold mean)')


def untuned_baseline(reports_dir=None):
    import json

    d = Path(reports_dir) if reports_dir else HPO_DIR.parent / 'reports'
    try:
        hold = json.loads((d / 'holdout_rf_eeg_ecg_s42.json').read_text())['auc']
        cv = json.loads((d / 'cv_rf_eeg_ecg_s42.json').read_text())['mean_auc']
    except (OSError, KeyError, TypeError, ValueError):
        return {'holdout_auc': UNTUNED_FALLBACK['holdout_auc'],
                'cv_mean_auc': UNTUNED_FALLBACK['cv_mean_auc'],
                'source': 'pinned fallback: baseline reports unreadable'}
    return {'holdout_auc': float(hold), 'cv_mean_auc': float(cv),
            'source': UNTUNED_SOURCE}

DEFAULT_REPORT = HPO_DIR / 'rf_tuned_s42.json'

SEARCH_SPACE = {
    'n_estimators': {'type': 'int', 'low': 100, 'high': 600, 'step': 100},
    'max_depth': {'type': 'int', 'low': 3, 'high': 30},
    'min_samples_leaf': {'type': 'int', 'low': 1, 'high': 20, 'log': True},
    'min_samples_split': {'type': 'int', 'low': 2, 'high': 20, 'log': True},
    'max_features': {'type': 'categorical',
                     'choices': ['sqrt', 'log2', 0.3, 0.6]},
}


class TunedRf(RfBaseline):

    def __init__(self, min_samples_split=2, max_features='sqrt', **kwargs):
        super().__init__(**kwargs)
        self.clf.set_params(min_samples_split=min_samples_split,
                            max_features=max_features)


@dataclasses.dataclass
class FoldSplit:
    number: int
    train: np.ndarray
    val: np.ndarray
    val_groups: np.ndarray = None


def suggest_params(trial, space=SEARCH_SPACE):
    params = {}
    for name, spec in space.items():
        if spec['type'] == 'categorical':
            params[name] = trial.suggest_categorical(name, spec['choices'])
        elif spec['type'] == 'float':
            params[name] = trial.suggest_float(
                name, spec['low'], spec['high'], log=spec.get('log', False))
        else:
            kwargs = {}
            if spec.get('step'):
                kwargs['step'] = int(spec['step'])
            if spec.get('log'):
                kwargs['log'] = True
            params[name] = trial.suggest_int(
                name, spec['low'], spec['high'], **kwargs)
    return params


def trial_seed(seed, fold_number, trial_number):
    return int(seed) + 1000 * int(fold_number) + int(trial_number)


def operating_point(val_probs, val_labels, target_fpr=TARGET_FPR):
    from evaluate import threshold_at_fpr
    return threshold_at_fpr(val_probs, val_labels, target_fpr)


def design_matrix(nfm):
    return nfm.node_features().reshape(nfm.n_clips, -1), np.asarray(nfm.labels)


def plan_folds(plan, nfm, folds=None):
    pids = np.asarray(nfm.patient_ids)
    selected = None if folds is None else {int(k) for k in folds}
    out = []
    for fold in sorted(plan.folds, key=lambda f: f.number):
        if selected is not None and fold.number not in selected:
            continue
        val = plan.clips_for(fold.val, nfm)
        out.append(FoldSplit(number=int(fold.number),
                             train=plan.clips_for(fold.train, nfm),
                             val=val, val_groups=pids[val]))
    if not out:
        raise ValueError('no plan fold selected for the RF search (got %r)'
                         % (folds,))
    return out


def _guard(auc):
    auc = float(auc)
    return auc if np.isfinite(auc) else -1.0


def fold_auc(y, fold, probs):
    probs = np.asarray(probs, dtype=float)
    if fold.val_groups is None:
        return _guard(compute_metrics(y[fold.val], probs)['auc'])
    clip_df = pd.DataFrame({'patient_id': fold.val_groups,
                            'outcome': np.asarray(y)[fold.val]})
    _, labels, patient_probs = patient_level_probs(clip_df, probs)
    return _guard(compute_metrics(labels, patient_probs)['auc'])


def evaluate_fold(X, y, fold, params, random_state, n_jobs=N_JOBS):
    clf = TunedRf(random_state=int(random_state), n_jobs=n_jobs, **params)
    clf.fit(X[fold.train], y[fold.train])
    return fold_auc(y, fold, clf.predict_proba(X[fold.val]))


def make_objective(X, y, folds, seed=SEED, n_jobs=N_JOBS):

    def objective(trial):
        params = suggest_params(trial)
        aucs = [evaluate_fold(X, y, fold, params,
                              trial_seed(seed, fold.number, trial.number),
                              n_jobs=n_jobs)
                for fold in folds]
        trial.set_user_attr('fold_numbers', [f.number for f in folds])
        trial.set_user_attr('fold_aucs', [float(a) for a in aucs])
        trial.set_user_attr('std_auc', float(np.std(aucs)))
        return float(np.mean(aucs))

    return objective


def run_study(X, y, folds, n_trials=N_TRIALS, seed=SEED, n_jobs=N_JOBS,
              study_name=STUDY_NAME, log=print):
    study = optuna.create_study(study_name=study_name, direction='maximize',
                                sampler=TPESampler(seed=int(seed)))

    def _timing(study_, trial):
        log('trial %3d | mean val AUC %.4f | %6.1fs | %s'
            % (trial.number, trial.value,
               trial.duration.total_seconds() if trial.duration else 0.0,
               dict(trial.params)))

    study.optimize(make_objective(X, y, folds, seed=seed, n_jobs=n_jobs),
                   n_trials=int(n_trials), callbacks=[_timing])
    completed = [t for t in study.trials
                 if t.state == optuna.trial.TrialState.COMPLETE]
    if not completed:
        raise ValueError('RF study %r holds no completed trial after %d '
                         'attempt(s)' % (study_name, int(n_trials)))
    return study


def build_report(study, folds, seed=SEED):
    best = study.best_trial
    fold_numbers = list(best.user_attrs['fold_numbers'])
    fold_aucs = list(best.user_attrs['fold_aucs'])
    if fold_numbers != [f.number for f in folds]:
        raise ValueError('best trial was scored on folds %r, report asked for '
                         '%r' % (fold_numbers, [f.number for f in folds]))
    return {
        'tool': 'rf_tuning',
        'model': 'rf',
        'study_name': study.study_name,
        'seed': int(seed),
        'n_trials': len(study.trials),
        'n_folds': len(folds),
        'best_params': dict(best.params),
        'mean_auc': float(best.value),
        'std_auc': float(best.user_attrs.get('std_auc', float('nan'))),
        'fold_aucs': {str(f.number): float(a)
                      for f, a in zip(folds, fold_aucs)},
        'untuned_baseline': untuned_baseline(),
        'tuned_minus_untuned_cv_mean': (float(best.value)
                                        - untuned_baseline()['cv_mean_auc']),
        'selection_rule': 'max mean patient-level validation AUC across the '
                          'plan folds (study.best_trial)',
        'objective': 'mean val AUC over the plan folds; RF random_state for '
                     'fold k in trial n = seed + 1000*k + n',
        'budget_source': BUDGET_SOURCE,
        'search_space': SEARCH_SPACE,
    }


def write_report(path, study, folds, seed=SEED):
    payload = build_report(study, folds, seed=seed)
    save_json(Path(path), payload)
    return payload
