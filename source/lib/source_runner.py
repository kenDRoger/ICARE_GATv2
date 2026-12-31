from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
import sys
from pathlib import Path

SOURCE_LIB = Path(__file__).resolve().parent
SOURCE_DIR = SOURCE_LIB.parent
REPO_ROOT = SOURCE_DIR.parent


def _prepend_pythonpath(env):
    entries = [str(SOURCE_LIB), str(SOURCE_DIR)]
    existing = env.get('PYTHONPATH', '')
    if existing:
        entries.extend(p for p in existing.split(os.pathsep) if p)
    seen = set()
    ordered = []
    for entry in entries:
        if entry not in seen:
            seen.add(entry)
            ordered.append(entry)
    env['PYTHONPATH'] = os.pathsep.join(ordered)


def setup_source_runtime():
    for entry in (str(SOURCE_DIR), str(SOURCE_LIB)):
        if entry not in sys.path:
            sys.path.insert(0, entry)
    try:
        import config_approach_b_v2 as config
    except ModuleNotFoundError as exc:
        if exc.name == 'config_approach_b_v2':
            return None
        raise
    apply_environment = getattr(config, 'apply_environment', None)
    if callable(apply_environment):
        apply_environment()
    return config


def make_parser(description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument('--dry-run', action='store_true',
                        help='print the planned command(s) without executing')
    parser.add_argument('--force', action='store_true',
                        help='ignore valid existing artifacts and rerun')
    parser.add_argument('--seed', type=int, default=42,
                        help='random seed (default: 42)')
    parser.add_argument('--device', default='auto',
                        help='compute device: auto, cpu or cuda (default: auto)')
    return parser


def _resolve_path(path):
    p = Path(path)
    return p if p.is_absolute() else REPO_ROOT / p


def _display_path(path):
    p = Path(path)
    try:
        return str(p.resolve().relative_to(REPO_ROOT.resolve()))
    except ValueError:
        return str(p)


def run_python_file(path, args=None, dry_run=False, cwd=None, env_extra=None):
    args = [str(a) for a in (args or [])]
    script = _resolve_path(path)
    if dry_run:
        print('[DRY-RUN] ' + shlex.join([_display_path(script), *args]))
        return 0
    if not script.exists():
        raise FileNotFoundError(f'script not found: {script}')
    setup_source_runtime()
    env = os.environ.copy()
    if env_extra:
        env.update({str(k): str(v) for k, v in env_extra.items()})
    _prepend_pythonpath(env)
    run_cwd = REPO_ROOT if cwd is None else _resolve_path(cwd)
    return subprocess.run(
        [sys.executable, str(script), *args],
        cwd=str(run_cwd),
        env=env,
    ).returncode


def skip_if_valid(paths, force=False, label=''):
    if force:
        return False
    if isinstance(paths, (str, Path)):
        paths = [paths]
    prefix = f'{label}: ' if label else ''
    for raw in paths:
        p = _resolve_path(raw)
        if not p.exists():
            return False
        if p.is_dir():
            try:
                next(p.iterdir())
            except StopIteration:
                return False
            continue
        if not p.is_file():
            return False
        if p.suffix.lower() == '.json':
            try:
                with p.open(encoding='utf-8') as fh:
                    json.load(fh)
            except (json.JSONDecodeError, UnicodeDecodeError, OSError) as exc:
                raise RuntimeError(
                    f'{prefix}corrupt JSON artifact {p}: {exc}'
                ) from exc
        elif p.stat().st_size <= 0:
            return False
    return True


def require_paths(paths, label='required paths'):
    if isinstance(paths, (str, Path)):
        paths = [paths]
    resolved = []
    missing = []
    for raw in paths:
        p = _resolve_path(raw)
        if p.exists():
            resolved.append(p)
        else:
            missing.append(str(p))
    if missing:
        raise FileNotFoundError(
            f'{label}: missing required path(s): ' + ', '.join(missing)
        )
    return resolved


def print_dry_plan(title, items):
    print(f'[DRY-RUN] {title}')
    for item in items:
        if isinstance(item, (tuple, list)):
            text = ' '.join(str(x) for x in item)
        else:
            text = str(item)
        print(f'  - {text}')
