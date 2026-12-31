#!/usr/bin/env python3
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / 'lib'))
from source_runner import (make_parser, print_dry_plan, require_paths,
                           setup_source_runtime)


class PlanError(ValueError):
    pass


def _check(condition, message):
    if not condition:
        raise PlanError(message)


def _check_split(blob, name):
    _check(isinstance(blob, dict), f'{name}: split must be a JSON object')
    for key in ('patients', 'n_patients', 'good', 'poor', 'poor_ratio'):
        _check(key in blob, f"{name}: missing field '{key}'")
    patients = blob['patients']
    _check(isinstance(patients, list) and patients,
           f'{name}: patients must be a non-empty list')
    _check(all(isinstance(p, str) and re.fullmatch(r'\d{4}', p)
               for p in patients),
           f'{name}: patient ids must be zero-padded 4-digit strings')
    _check(len(set(patients)) == len(patients),
           f'{name}: duplicate patient ids')
    n, good, poor = blob['n_patients'], blob['good'], blob['poor']
    _check(isinstance(n, int) and n == len(patients),
           f'{name}: n_patients does not match the patients list')
    _check(isinstance(good, int) and isinstance(poor, int)
           and good >= 0 and poor >= 0 and good + poor == n,
           f'{name}: good + poor does not equal n_patients')
    _check(abs(float(blob['poor_ratio']) - poor / n) < 1e-6,
           f'{name}: poor_ratio does not match poor / n_patients')
    return set(patients), good, poor


def validate_plan_data(data, seed=42, n_folds=10, test_fraction=0.2):
    _check(isinstance(data, dict), 'plan must be a JSON object')
    for key in ('seed', 'test_fraction', 'n_splits', 'holdout', 'cv_pool',
                'folds'):
        _check(key in data, f"plan missing field '{key}'")
    _check(data['seed'] == seed,
           f"plan seed {data['seed']} does not match requested seed {seed}")
    _check(abs(float(data['test_fraction']) - float(test_fraction)) < 1e-9,
           f"plan test_fraction {data['test_fraction']} does not match "
           f'expected {test_fraction}')
    _check(data['n_splits'] == n_folds,
           f"plan n_splits {data['n_splits']} does not match expected "
           f'{n_folds}')
    folds = data['folds']
    _check(isinstance(folds, list) and len(folds) == n_folds,
           f'expected {n_folds} folds, found '
           f'{len(folds) if isinstance(folds, list) else "non-list"}')

    hold_patients, hold_good, hold_poor = _check_split(data['holdout'],
                                                       'holdout')
    pool = data['cv_pool']
    _check(isinstance(pool, dict)
           and all(k in pool for k in ('n_patients', 'good', 'poor',
                                       'poor_ratio')),
           'cv_pool: missing fields (n_patients/good/poor/poor_ratio)')

    val_sets = []
    for index, fold in enumerate(folds, start=1):
        _check(isinstance(fold, dict), f'fold {index}: must be a JSON object')
        _check(fold.get('number') == index,
               f"fold {index}: unexpected fold number {fold.get('number')}")
        train, train_good, train_poor = _check_split(fold.get('train'),
                                                     f'fold {index} train')
        val, val_good, val_poor = _check_split(fold.get('val'),
                                               f'fold {index} val')
        _check(not (train & val),
               f'fold {index}: train/validation patients overlap')
        val_sets.append((fold['number'], val, val_good, val_poor,
                         train, train_good, train_poor))

    for i in range(len(val_sets)):
        for j in range(i + 1, len(val_sets)):
            _check(not (val_sets[i][1] & val_sets[j][1]),
                   f'validation patients overlap between folds '
                   f'{val_sets[i][0]} and {val_sets[j][0]}')
    pool_patients = set().union(*[v for _, v, _, _, _, _, _ in val_sets])
    _check(not (hold_patients & pool_patients),
           'holdout overlaps the CV pool')
    _check(len(pool_patients) == pool['n_patients'],
           'cv_pool n_patients does not equal the union of fold '
           'validation splits')
    _check(sum(g for _, _, g, _, _, _, _ in val_sets) == pool['good'],
           'fold validation good counts do not sum to cv_pool.good')
    _check(sum(p for _, _, _, p, _, _, _ in val_sets) == pool['poor'],
           'fold validation poor counts do not sum to cv_pool.poor')
    sizes = [len(v) for _, v, _, _, _, _, _ in val_sets]
    _check(max(sizes) - min(sizes) <= 1,
           'fold validation sizes differ by more than one patient')

    for number, val, val_good, val_poor, train, train_good, train_poor \
            in val_sets:
        _check(train == pool_patients - val,
               f'fold {number}: train patients are not the CV pool minus '
               f'the validation split')
        _check(len(train) == pool['n_patients'] - len(val),
               f'fold {number}: train n_patients does not match pool - val')
        _check(train_good == pool['good'] - val_good,
               f'fold {number}: train good count does not match pool - val')
        _check(train_poor == pool['poor'] - val_poor,
               f'fold {number}: train poor count does not match pool - val')

    return {
        'seed': data['seed'],
        'test_fraction': data['test_fraction'],
        'n_splits': data['n_splits'],
        'holdout': data['holdout'],
        'cv_pool': data['cv_pool'],
        'n_patients': data['holdout']['n_patients'] + pool['n_patients'],
    }


def validate_file(plan_path, seed=42, n_folds=10, test_fraction=0.2):
    require_paths([plan_path], label='canonical CV plan')
    try:
        with open(plan_path, encoding='utf-8') as fh:
            data = json.load(fh)
    except (json.JSONDecodeError, UnicodeDecodeError, OSError) as exc:
        raise PlanError(f'malformed plan JSON {plan_path}: {exc}') from exc
    return validate_plan_data(data, seed=seed, n_folds=n_folds,
                              test_fraction=test_fraction)


def main(argv=None):
    parser = make_parser(
        'Read and validate the canonical Approach-B v2 CV split plan '
        '(read-only: no splits/ output, no training).')
    args = parser.parse_args(argv)
    config = setup_source_runtime()
    if config is None:
        print('05_cv: config_approach_b_v2 is unavailable', file=sys.stderr)
        return 1
    plan_path = config.CANONICAL_CV_PLAN_FILE

    if args.dry_run:
        print_dry_plan('05_cv: validate canonical split plan', [
            ('read-only validation of', plan_path),
            (f'seed={args.seed} n_splits={config.N_FOLDS} '
             f'test_fraction={config.HOLDOUT_FRACTION}'),
            'checks: JSON load, expected fields, fold count, '
            'patient disjointness, count consistency',
            'writes: none (no splits/ artifact, no training, no fold fitting)',
        ])
        return 0

    try:
        summary = validate_file(
            plan_path, seed=args.seed, n_folds=config.N_FOLDS,
            test_fraction=config.HOLDOUT_FRACTION)
    except (OSError, PlanError) as exc:
        print(f'05_cv: {exc}', file=sys.stderr)
        return 1

    hold, pool = summary['holdout'], summary['cv_pool']
    print(f'CV plan valid: {plan_path}')
    print(f"  seed={summary['seed']} test_fraction={summary['test_fraction']} "
          f"n_splits={summary['n_splits']} "
          f"patients={summary['n_patients']}")
    print(f"  holdout: n={hold['n_patients']} good={hold['good']} "
          f"poor={hold['poor']} poor_ratio={hold['poor_ratio']:.3f}")
    print(f"  cv_pool: n={pool['n_patients']} good={pool['good']} "
          f"poor={pool['poor']} poor_ratio={pool['poor_ratio']:.3f}")
    print(f'  folds: {summary["n_splits"]} validated; validation splits are '
          f'disjoint and partition the CV pool; holdout is disjoint')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
