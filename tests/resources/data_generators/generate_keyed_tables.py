"""
Small tables with keys, for operations that pair rows by key or by label (merges, joins, and indexes). They are small,
so that many-to-many merges remain small enough to calculate with pandas.
"""

from pathlib import Path

import numpy as np
import pandas as pd

import tests.resources.data_generators.generator_defaults as defaults
from tests.resources.data_generators.data_generator_decorator import is_data_generator

_RECORD_COUNT = 60
_KEYS = ["a", "b", "c", "d"]


@is_data_generator("keyed_records")
def generate_keyed_records(output_path: Path, write_to_file: bool = True) -> pd.DataFrame:
    """
    Records with a unique `id` in shuffled order, a duplicated `key` with missing values, a duplicated `group`, and
    features with (`value`) and without (`weight`) missing values.
    """
    rng = np.random.default_rng(defaults.SEED)
    ids = rng.permutation(np.arange(1000, 1000 + _RECORD_COUNT))
    keys = rng.choice(_KEYS, size=_RECORD_COUNT).astype(object)
    keys[rng.choice(_RECORD_COUNT, size=5, replace=False)] = None
    groups = rng.integers(0, 5, size=_RECORD_COUNT)
    values = np.round(rng.normal(0, 10, size=_RECORD_COUNT), 0)
    values[rng.choice(_RECORD_COUNT, size=6, replace=False)] = np.nan
    weights = rng.integers(0, 10, size=_RECORD_COUNT)
    df = pd.DataFrame(dict(id=ids, key=keys, group=groups, value=values, weight=weights))
    if write_to_file:
        df.to_csv(output_path, index=False)
    return df


@is_data_generator("key_lookup")
def generate_key_lookup(output_path: Path, write_to_file: bool = True) -> pd.DataFrame:
    """
    A lookup table whose `key` repeats `a`, lacks `d`, adds `e`, and has a missing key, which matches the missing keys
    of `keyed_records` in a merge. Its `label` has a missing value.
    """
    keys = ["a", "a", "b", "c", "e", None]
    scores = [1, 2, 3, 4, 5, 6]
    labels = ["x", "y", None, "x", "z", "y"]
    df = pd.DataFrame(dict(key=keys, score=scores, label=labels))
    if write_to_file:
        df.to_csv(output_path, index=False)
    return df


@is_data_generator("unique_key_lookup")
def generate_unique_key_lookup(output_path: Path, write_to_file: bool = True) -> pd.DataFrame:
    """A lookup table with unique, complete keys that lacks `d` and adds `e`, and a `score` without missing values."""
    df = pd.DataFrame(dict(key=["a", "b", "c", "e"], score=[10, 20, 30, 40]))
    if write_to_file:
        df.to_csv(output_path, index=False)
    return df
