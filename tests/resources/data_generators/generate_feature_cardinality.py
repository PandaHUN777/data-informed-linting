from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd

import tests.resources.data_generators.generator_defaults as defaults
from tests.resources.data_generators.data_generator_decorator import is_data_generator


def _generate_feature_cardinality_dataset(output_path: Path, cardinality: int, write_to_file: bool) -> pd.DataFrame:
    unique_values = np.linspace(0.0, 1.0, cardinality)
    values = np.resize(unique_values, defaults.SAMPLE_SIZE)
    np.random.default_rng(defaults.SEED).shuffle(values)
    df = pd.DataFrame({"x1": values})

    if write_to_file:
        df.to_csv(output_path, index=False)
    return df


def _generate_unequal_feature_cardinality_dataset(
    output_path: Path, cardinality_difference: int, write_to_file: bool
) -> pd.DataFrame:
    low_cardinality_values = np.linspace(0.0, 1.0, 10)
    high_cardinality_values = np.linspace(0.0, 1.0, 10 + cardinality_difference)
    rng = np.random.default_rng(defaults.SEED)
    low_values = np.resize(low_cardinality_values, defaults.SAMPLE_SIZE)
    high_values = np.resize(high_cardinality_values, defaults.SAMPLE_SIZE)
    rng.shuffle(low_values)
    rng.shuffle(high_values)
    df = pd.DataFrame({"x1": low_values, "x2": high_values})

    if write_to_file:
        df.to_csv(output_path, index=False)
    return df


def _generate_feature_cardinalities_dataset(
    output_path: Path, cardinalities: Sequence[int], write_to_file: bool
) -> pd.DataFrame:
    """Generates features `x1`, `x2`, ... with the given cardinalities, where a cardinality of 1 is a constant column."""
    rng = np.random.default_rng(defaults.SEED)
    columns = dict()
    for index, cardinality in enumerate(cardinalities, start=1):
        unique_values = np.linspace(0.0, 1.0, cardinality)
        values = np.resize(unique_values, defaults.SAMPLE_SIZE)
        rng.shuffle(values)
        columns[f"x{index}"] = values
    df = pd.DataFrame(columns)

    if write_to_file:
        df.to_csv(output_path, index=False)
    return df


@is_data_generator("feature_cardinality_10")
def generate_low_cardinality_dataset(output_path: Path, write_to_file: bool = True) -> pd.DataFrame:
    return _generate_feature_cardinality_dataset(output_path, cardinality=10, write_to_file=write_to_file)


@is_data_generator("feature_cardinality_100")
def generate_moderate_cardinality_dataset(output_path: Path, write_to_file: bool = True) -> pd.DataFrame:
    return _generate_feature_cardinality_dataset(output_path, cardinality=100, write_to_file=write_to_file)


@is_data_generator("feature_cardinality_10000")
def generate_high_cardinality_dataset(output_path: Path, write_to_file: bool = True) -> pd.DataFrame:
    return _generate_feature_cardinality_dataset(output_path, cardinality=10000, write_to_file=write_to_file)


@is_data_generator("unequal_feature_cardinalities_10")
def generate_unequal_feature_cardinalities_10_dataset(output_path: Path, write_to_file: bool = True) -> pd.DataFrame:
    return _generate_unequal_feature_cardinality_dataset(output_path, cardinality_difference=10, write_to_file=write_to_file)


@is_data_generator("unequal_feature_cardinalities_100")
def generate_unequal_feature_cardinalities_100_dataset(output_path: Path, write_to_file: bool = True) -> pd.DataFrame:
    return _generate_unequal_feature_cardinality_dataset(output_path, cardinality_difference=100, write_to_file=write_to_file)


@is_data_generator("unequal_feature_cardinalities_10000")
def generate_unequal_feature_cardinalities_10000_dataset(output_path: Path, write_to_file: bool = True) -> pd.DataFrame:
    return _generate_unequal_feature_cardinality_dataset(output_path, cardinality_difference=10000, write_to_file=write_to_file)


@is_data_generator("constant_features")
def generate_constant_features_dataset(output_path: Path, write_to_file: bool = True) -> pd.DataFrame:
    df = _generate_feature_cardinalities_dataset(output_path, cardinalities=[1, 1], write_to_file=write_to_file)
    return df


@is_data_generator("equal_feature_cardinalities_with_constant_feature")
def generate_equal_feature_cardinalities_with_constant_feature_dataset(
    output_path: Path, write_to_file: bool = True
) -> pd.DataFrame:
    df = _generate_feature_cardinalities_dataset(output_path, cardinalities=[10, 10, 1], write_to_file=write_to_file)
    return df


@is_data_generator("unequal_feature_cardinalities_with_constant_feature")
def generate_unequal_feature_cardinalities_with_constant_feature_dataset(
    output_path: Path, write_to_file: bool = True
) -> pd.DataFrame:
    df = _generate_feature_cardinalities_dataset(output_path, cardinalities=[10, 110, 1], write_to_file=write_to_file)
    return df
