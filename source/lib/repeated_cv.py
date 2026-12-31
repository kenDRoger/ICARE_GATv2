from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

import cv
from cv import (MIN_PATIENTS_PER_CLASS, POOR_RATIO_RANGE, SEED, Fold,
                _canon_patient_id, _class_counts)

N_REPEATS = 5
N_SPLITS = 5


@dataclass
class RepeatedFold(Fold):
    repeat: int = -1
    seed: int = -1
    good: int = 0
    poor: int = 0


@dataclass
class Repeat:
    index: int
    seed: int
    folds: list


@dataclass
class RepeatedCVPlan:
    seed: int
    n_repeats: int
    n_splits: int
    patients: np.ndarray
    repeats: list

    @property
    def cv_pool_patients(self):
        return self.patients

    @property
    def folds(self):
        return [f for rep in self.repeats for f in rep.folds]

    def clips_for(self, patients, nfm):
        return cv.CVPlan.clips_for(self, patients, nfm)



def build_repeated_plan(patient_ids, labels, n_repeats=N_REPEATS,
                        n_splits=N_SPLITS, seed=SEED):
    ids = np.asarray([_canon_patient_id(p) for p in patient_ids])
    y = np.asarray(labels).astype(int)
    assert ids.shape == y.shape, f'{len(ids)} ids vs {len(y)} labels'
    assert len(np.unique(ids)) == len(ids), 'duplicate patient ids'
    outcomes_by_id = pd.Series(y, index=ids)

    repeats = []
    for i in range(n_repeats):
        repeat_seed = seed + i
        skf = StratifiedKFold(n_splits=n_splits, shuffle=True,
                              random_state=repeat_seed)
        folds = []
        for k, (tr_idx, va_idx) in enumerate(skf.split(ids, y), start=1):
            val = np.sort(ids[va_idx])
            good, poor = _class_counts(val, outcomes_by_id)
            folds.append(RepeatedFold(number=k,
                                      train=np.sort(ids[tr_idx]),
                                      val=val,
                                      repeat=i, seed=repeat_seed,
                                      good=good, poor=poor))
        repeats.append(Repeat(index=i, seed=repeat_seed, folds=folds))

    plan = RepeatedCVPlan(seed=seed, n_repeats=n_repeats, n_splits=n_splits,
                          patients=ids, repeats=repeats)
    validate_repeated_plan(plan, ids, y)
    return plan



def validate_repeated_plan(plan, patient_ids, labels,
                           ratio_range=POOR_RATIO_RANGE,
                           min_per_class=MIN_PATIENTS_PER_CLASS):
    ids = np.asarray([_canon_patient_id(p) for p in patient_ids])
    y = np.asarray(labels).astype(int)
    assert ids.shape == y.shape, f'{len(ids)} ids vs {len(y)} labels'
    outcomes_by_id = pd.Series(y, index=ids)
    all_ids = set(ids.tolist())

    assert len(plan.repeats) == plan.n_repeats, \
        f'{len(plan.repeats)} repeats, expected {plan.n_repeats}'
    assert len({r.seed for r in plan.repeats}) == len(plan.repeats), \
        'repeats must use distinct seeds'

    for rep in plan.repeats:
        assert rep.seed == plan.seed + rep.index, \
            f'repeat {rep.index}: seed {rep.seed} != {plan.seed + rep.index}'
        assert len(rep.folds) == plan.n_splits, \
            f'repeat {rep.index}: {len(rep.folds)} folds, expected {plan.n_splits}'
        seen = set()
        for f in rep.folds:
            val, train = set(f.val.tolist()), set(f.train.tolist())
            assert not (seen & val), \
                f'repeat {rep.index}: patient validated twice in fold {f.number}'
            seen |= val
            assert not (train & val), \
                f'repeat {rep.index} fold {f.number}: train/val overlap'
            assert train | val == all_ids, \
                f'repeat {rep.index} fold {f.number}: split misses patients'

            for name, pids in (('train', f.train), ('val', f.val)):
                good, poor = _class_counts(pids, outcomes_by_id)
                if name == 'val':
                    assert (good, poor) == (f.good, f.poor), \
                        f'repeat {rep.index} fold {f.number}: reported counts ' \
                        f'{(f.good, f.poor)} != {(good, poor)}'
                if good < min_per_class or poor < min_per_class:
                    raise ValueError(
                        f'repeat {rep.index} fold {f.number} {name}: fewer than '
                        f'{min_per_class} patients in a class — '
                        f'good={good}, poor={poor}')
                ratio = poor / (good + poor)
                if not ratio_range[0] <= ratio <= ratio_range[1]:
                    raise ValueError(
                        f'repeat {rep.index} fold {f.number} {name}: poor ratio '
                        f'{ratio:.3f} outside {ratio_range} — '
                        f'good={good}, poor={poor}')
        assert seen == all_ids, \
            f'repeat {rep.index}: {len(all_ids - seen)} patients missing, ' \
            f'{len(seen - all_ids)} unknown'
    return summarize_repeated_plan(plan, ids, y)


def summarize_repeated_plan(plan, patient_ids, labels):
    ids = np.asarray([_canon_patient_id(p) for p in patient_ids])
    y = np.asarray(labels).astype(int)
    outcomes_by_id = pd.Series(y, index=ids)

    def blob(patient_ids):
        good, poor = _class_counts(patient_ids, outcomes_by_id)
        total = good + poor
        return {'n_patients': total, 'good': good, 'poor': poor,
                'poor_ratio': (poor / total) if total else 0.0}

    return {
        'seed': plan.seed,
        'n_repeats': plan.n_repeats,
        'n_splits': plan.n_splits,
        'repeats': [{'index': rep.index,
                     'seed': rep.seed,
                     'folds': [{'number': f.number,
                                'repeat': f.repeat,
                                'seed': f.seed,
                                'train': blob(f.train),
                                'val': blob(f.val)}
                               for f in rep.folds]}
                    for rep in plan.repeats],
    }


def aggregate_auc(plan, fold_aucs):
    aucs = np.asarray(fold_aucs, dtype=float)
    folds = plan.folds
    assert len(aucs) == len(folds), \
        f'expected {len(folds)} fold AUCs, got {len(aucs)}'
    grouped = [[a for a, f in zip(aucs, folds) if f.repeat == r]
               for r in range(plan.n_repeats)]
    repeat_means = [float(np.mean(g)) for g in grouped]
    return {
        'n_folds': len(folds),
        'n_repeats': plan.n_repeats,
        'mean_auc': float(aucs.mean()),
        'sd_across_repeats': (float(np.std(repeat_means, ddof=1))
                              if len(repeat_means) > 1 else 0.0),
        'sd_across_folds': (float(np.std(aucs, ddof=1))
                            if len(aucs) > 1 else 0.0),
        'repeat_means': repeat_means,
    }
