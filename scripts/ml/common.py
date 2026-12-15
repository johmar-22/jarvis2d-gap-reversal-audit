"""Shared utilities of the machine-learning scripts.

The scripts work in their own folder tree, output/ml/ in the repository (or $GAPAUDIT_ML), and never write to data/.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import platform
import random
import shutil
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

__all__ = ['PROJ', 'STORE', 'SUBDIRS', 'ensure_tree', 'make_run_id', 'get_logger',
           'save_config', 'set_seeds', 'to_num', 'sha256', 'save_table',
           'load_table', 'DEFAULT_SEED']

REPO = Path(__file__).resolve().parents[2]
PROJ = Path(os.environ.get('GAPAUDIT_ML', REPO / 'output' / 'ml'))
STORE = str(Path(os.environ.get('GAPAUDIT_CACHE', REPO / '.cache')) / 'jarvis_figshare')   # JARVIS downloads
SUBDIRS = ['config', 'data/raw', 'data/processed', 'features', 'splits',
           'models', 'results', 'figures', 'logs', 'manifest']
DEFAULT_SEED = 42

# JARVIS uses these strings where a value is absent.
MISSING_SENTINELS = ('na', 'NA', 'N/A', 'None', 'none', 'nan', 'NaN', '', '-')


def ensure_tree(root: Path = PROJ) -> Path:
    """Create the working tree if any part of it is missing."""
    for d in SUBDIRS:
        (root / d).mkdir(parents=True, exist_ok=True)
    Path(STORE).mkdir(parents=True, exist_ok=True)
    frozen, local = REPO / 'data/raw/dft_3d_subset.parquet', root / 'data/raw/dft_3d_subset.parquet'
    if frozen.is_file() and not local.exists():      # the frozen scalar columns of the three-dimensional table
        shutil.copyfile(frozen, local)
    return root


def make_run_id(tag: str, seed: int = DEFAULT_SEED) -> str:
    """Return an identifier of the form ml_03_20260906_143512_seed42."""
    return f"{tag}_{datetime.now():%Y%m%d_%H%M%S}_seed{seed}"


def get_logger(run_id: str, level: int = logging.INFO) -> logging.Logger:
    """Logger writing to stdout and to logs/<run_id>.log.

    Handlers are cleared first so that a repeated call does not duplicate log lines.
    """
    ensure_tree()
    logger = logging.getLogger(run_id)
    logger.setLevel(level)
    logger.handlers.clear()
    logger.propagate = False

    fmt = logging.Formatter('%(asctime)s  %(levelname)-7s  %(message)s',
                            datefmt='%Y-%m-%d %H:%M:%S')

    fh = logging.FileHandler(PROJ / 'logs' / f'{run_id}.log', mode='a', encoding='utf-8')
    fh.setFormatter(fmt)
    logger.addHandler(fh)

    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    logger.addHandler(sh)

    logger.info('run_id=%s  python=%s  platform=%s',
                run_id, platform.python_version(), platform.platform())
    return logger


def save_config(run_id: str, cfg: dict) -> Path:
    """Write config/<run_id>.json, stamping the run id and time into it."""
    ensure_tree()
    payload = dict(cfg)
    payload.setdefault('run_id', run_id)
    payload.setdefault('saved_at', datetime.now().isoformat(timespec='seconds'))
    path = PROJ / 'config' / f'{run_id}.json'
    path.write_text(json.dumps(payload, indent=2, default=str))
    return path


def set_seeds(seed: int = DEFAULT_SEED) -> int:
    """Seed python and numpy, and export PYTHONHASHSEED.

    PYTHONHASHSEED is read by the interpreter at start-up, so setting it here
    affects child processes only, not this session's hash randomisation. It is
    set anyway so that any subprocess inherits it, and so the value is recorded
    in the environment alongside the run.
    """
    os.environ['PYTHONHASHSEED'] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    return seed


def to_num(values) -> pd.Series:
    """Coerce a JARVIS column to float, mapping missing-value sentinels to NaN.

    Masks with .where() before pd.to_numeric so the deprecated Series.replace
    downcasting path is never taken.
    """
    s = pd.Series(values)
    if s.dtype == object:
        mask = s.isin(MISSING_SENTINELS)
        s = s.where(~mask)
    return pd.to_numeric(s, errors='coerce')


def sha256(path) -> str:
    """Hash a file, for recording dataset identity in a manifest."""
    h = hashlib.sha256()
    with open(path, 'rb') as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def save_table(df: pd.DataFrame, relpath: str, index: bool = False) -> Path:
    """Save a dataframe under the project root; .parquet or .csv by extension."""
    path = PROJ / relpath
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix == '.parquet':
        df.to_parquet(path, index=index)
    elif path.suffix == '.csv':
        df.to_csv(path, index=index)
    else:
        raise ValueError(f'unsupported extension: {path.suffix}')
    return path


def load_table(relpath: str) -> pd.DataFrame:
    """Load a dataframe saved by save_table."""
    path = PROJ / relpath
    if path.suffix == '.parquet':
        return pd.read_parquet(path)
    if path.suffix == '.csv':
        return pd.read_csv(path)
    raise ValueError(f'unsupported extension: {path.suffix}')
