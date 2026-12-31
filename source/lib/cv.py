from dataclasses import dataclass
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split

from paths import MANIFEST_FILE, METADATA_FILE, REPORTS_DIR, ensure_dirs

log = logging.getLogger('icare_model.cv')

SEED = 42
HOLDOUT_FRAC = 0.20
N_FOLDS = 10
POOR_RATIO_RANGE = (0.50, 0.70)
MIN_PATIENTS_PER_CLASS = 2


def _canon_patient_id(value):
    return str(int(value)).zfill(4)


@dataclass
class Fold:
    number: int
    train: np.ndarray
    val: np.ndarray


@dataclass
class CVPlan:
    seed: int
    test_fraction: float
    n_splits: int
    test_patients: np.ndarray
    cv_pool_patients: np.ndarray
    folds: list

    def clips_for(self, patients, nfm):
        return np.flatnonzero(np.isin(nfm.patient_ids, np.asarray(patients)))



def load_patient_outcomes(metadata_path=METADATA_FILE):
    if MANIFEST_FILE.exists():
        with MANIFEST_FILE.open() as fh:
            manifest = json.load(fh)
        rows = {}
        for item in manifest.get('attempts', []):
            if (item.get('window') == 'early'
                    and item.get('selection_status') == 'selected'
                    and item.get('integrity_status') == 'passed'):
                pid = _canon_patient_id(item['patient_id'])
                rows[pid] = int(item['outcome_label'])
        if rows:
            from paths import PARQUET_FILE
            available = set(pd.read_parquet(PARQUET_FILE, columns=['Patient_ID'])
                            ['Patient_ID'].astype(str)
                            .str.removesuffix('_late').str.zfill(4))
            rows = {pid: label for pid, label in rows.items()
                    if pid in available}
            return (pd.DataFrame({'patient_id': list(rows),
                                  'outcome_label': list(rows.values())})
                    .sort_values('patient_id').reset_index(drop=True))

    df = pd.read_csv(metadata_path)[['patient_id', 'outcome_label']].copy()
    df['patient_id'] = df['patient_id'].map(_canon_patient_id)
    df['outcome_label'] = df['outcome_label'].astype(int)
    return df.sort_values('patient_id').reset_index(drop=True)


def stratified_holdout(df, test_fraction=HOLDOUT_FRAC, seed=SEED):
    ids = np.asarray(df['patient_id'])
    y = np.asarray(df['outcome_label'])
    pool, test = train_test_split(ids, stratify=y,
                                  test_size=test_fraction, random_state=seed)
    return np.sort(test).astype(str), np.sort(pool).astype(str)


def stratified_kfold_patients(pool_patients, pool_outcomes,
                              n_splits=N_FOLDS, seed=SEED):
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    folds = []
    for k, (tr_idx, va_idx) in enumerate(skf.split(pool_patients, pool_outcomes),
                                         start=1):
        folds.append(Fold(number=k,
                          train=np.sort(pool_patients[tr_idx]).astype(str),
                          val=np.sort(pool_patients[va_idx]).astype(str)))
    return folds


def split_inner(patients, outcomes, train_fraction=0.80, seed=SEED):
    ids = np.asarray(patients)
    y = np.asarray(outcomes)
    inner_train, inner_val = train_test_split(ids, stratify=y,
                                              test_size=1.0 - train_fraction,
                                              random_state=seed)
    return np.sort(inner_train).astype(str), np.sort(inner_val).astype(str)



def build_plan(df=None, test_fraction=HOLDOUT_FRAC, n_splits=N_FOLDS, seed=SEED):
    if df is None:
        df = load_patient_outcomes()
    test_patients, pool_patients = stratified_holdout(df, test_fraction, seed)
    outcomes_by_id = df.set_index('patient_id')['outcome_label']
    pool_outcomes = outcomes_by_id.loc[pool_patients].to_numpy()
    folds = stratified_kfold_patients(pool_patients, pool_outcomes, n_splits, seed)
    plan = CVPlan(seed=seed, test_fraction=test_fraction, n_splits=n_splits,
                  test_patients=test_patients,
                  cv_pool_patients=pool_patients, folds=folds)
    validate_plan(plan, df)
    return plan



def _class_counts(patient_ids, outcomes_by_id):
    ids = np.asarray(sorted(patient_ids))
    values = outcomes_by_id.loc[ids]
    return int((values == 0).sum()), int((values == 1).sum())


def summarize_plan(plan, df):
    outcomes_by_id = df.set_index('patient_id')['outcome_label']

    def blob(patient_ids):
        good, poor = _class_counts(patient_ids, outcomes_by_id)
        total = good + poor
        return {'n_patients': total, 'good': good, 'poor': poor,
                'poor_ratio': (poor / total) if total else 0.0}

    return {
        'seed': plan.seed,
        'test_fraction': plan.test_fraction,
        'n_splits': plan.n_splits,
        'holdout': {'patients': plan.test_patients.tolist(),
                    **blob(plan.test_patients)},
        'cv_pool': blob(plan.cv_pool_patients),
        'folds': [{'number': f.number,
                   'train': {'patients': f.train.tolist(), **blob(f.train)},
                   'val': {'patients': f.val.tolist(), **blob(f.val)}}
                  for f in sorted(plan.folds, key=lambda f: f.number)],
    }


def validate_plan(plan, df, ratio_range=POOR_RATIO_RANGE,
                  min_per_class=MIN_PATIENTS_PER_CLASS):
    outcomes_by_id = df.set_index('patient_id')['outcome_label']

    def poor_ratio(patient_ids):
        ids = np.asarray(sorted(patient_ids))
        if len(ids) == 0:
            return np.nan
        return float(outcomes_by_id.loc[ids].mean())

    all_ids = set(df['patient_id'])
    test_set = set(plan.test_patients.tolist())
    pool_set = set(plan.cv_pool_patients.tolist())

    assert test_set.isdisjoint(pool_set), 'holdout overlaps the CV pool'
    assert test_set | pool_set == all_ids, 'plan does not cover every patient'

    val_sets = [set(f.val.tolist()) for f in plan.folds]
    for i in range(len(val_sets)):
        for j in range(i + 1, len(val_sets)):
            assert val_sets[i].isdisjoint(val_sets[j]), \
                f'validation patients overlap between folds {i + 1} and {j + 1}'
    assert set().union(*val_sets) == pool_set, \
        'fold validation splits do not partition the CV pool'
    assert set().union(*(set(f.train.tolist()) for f in plan.folds)) == pool_set, \
        'fold training splits do not cover the whole CV pool'

    for f in plan.folds:
        assert len(set(f.train) & set(f.val)) == 0, \
            f'fold {f.number}: training/validation patients overlap'
        assert set(f.train) | set(f.val) == pool_set, \
            f'fold {f.number}: split does not cover the CV pool'

        r_train = poor_ratio(f.train)
        r_val = poor_ratio(f.val)
        assert ratio_range[0] <= r_train <= ratio_range[1], \
            f'fold {f.number} train poor ratio {r_train:.3f} outside {ratio_range}'
        assert ratio_range[0] <= r_val <= ratio_range[1], \
            f'fold {f.number} val poor ratio {r_val:.3f} outside {ratio_range}'

        for name, ids in (('train', f.train), ('val', f.val)):
            good, poor = _class_counts(ids, outcomes_by_id)
            assert good >= min_per_class and poor >= min_per_class, \
                f'fold {f.number} {name}: fewer than {min_per_class} patients in a class ' \
                f'(good={good}, poor={poor})'

    r_test = poor_ratio(plan.test_patients)
    assert ratio_range[0] <= r_test <= ratio_range[1], \
        f'holdout poor ratio {r_test:.3f} outside {ratio_range}'

    return summarize_plan(plan, df)


def render_plan_summary(summary):
    lines = [f"CV plan | seed={summary['seed']} | holdout={summary['test_fraction']:.0%} | {summary['n_splits']}-fold",
             f"holdout : n={summary['holdout']['n_patients']:3d}  good/poor={summary['holdout']['good']}/{summary['holdout']['poor']}  poor={summary['holdout']['poor_ratio']:.3f}",
             f"pool    : n={summary['cv_pool']['n_patients']:3d}  good/poor={summary['cv_pool']['good']}/{summary['cv_pool']['poor']}  poor={summary['cv_pool']['poor_ratio']:.3f}",
             "fold | train_n | train_poor | val_n | val_poor"]
    for f in summary['folds']:
        t, v = f['train'], f['val']
        lines.append(f"{f['number']:4d} | {t['n_patients']:7d} | {t['poor_ratio']:11.3f} | {v['n_patients']:5d} | {v['poor_ratio']:8.3f}")
    return '\n'.join(lines)


def save_plan(summary, out_path=None):
    if out_path is None:
        ensure_dirs()
        tag = '' if summary.get('n_splits', 10) == 10 else '_f8'
        out_path = (REPORTS_DIR / ('cv_plan_{}{}.json'.format(summary['seed'], tag)))
    out_path = Path(out_path)
    out_path.write_text(json.dumps(summary, indent=2))
    return out_path



def main():
    df = load_patient_outcomes()
    plan = build_plan(df)
    summary = validate_plan(plan, df)
    print(render_plan_summary(summary))
    saved = save_plan(summary)
    print(f'plan saved to {saved}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())