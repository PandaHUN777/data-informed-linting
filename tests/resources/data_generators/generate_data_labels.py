from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd

import tests.resources.data_generators.generator_defaults as defaults
from tests.resources.data_generators.data_generator_decorator import is_data_generator


@is_data_generator("multiclass_labels")
def generate_multiclass_data_labels(
    output_path: Path, class_count: int = defaults.MULTICLASS_COUNT, write_to_file: bool = True
):
    np.random.seed(defaults.SEED)
    class_size = defaults.SAMPLE_SIZE // class_count
    left_overs = defaults.SAMPLE_SIZE % class_count

    entries = list()
    for i in range(class_count):
        real_class_size = class_size + 1 if i < left_overs else class_size
        new_entries = (i for _ in range(real_class_size))
        entries.extend(new_entries)

    np.random.shuffle(entries)
    df = pd.DataFrame(entries, columns=["y"])

    if write_to_file:
        df.to_csv(output_path, index=False)
    return df


@is_data_generator("binary_labels")
def generate_binary_data_labels(output_path: Path, write_to_file: bool = True):
    return generate_multiclass_data_labels(output_path=output_path, class_count=2, write_to_file=write_to_file)


@is_data_generator("imbalanced_binary_labels")
def generate_imbalanced_binary_data_labels(output_path: Path, write_to_file: bool = True):
    np.random.seed(defaults.SEED)
    class_count = 2
    opts = list(range(class_count))
    probs = [defaults.CLASS_IMBALANCE, 1 - defaults.CLASS_IMBALANCE]
    data = np.random.choice(opts, size=(defaults.SAMPLE_SIZE, 1), p=probs)
    df = pd.DataFrame(data, columns=["y"])
    if write_to_file:
        df.to_csv(output_path, index=False)
    return df


_IMBALANCED_MULTICLASS_PROPORTIONS = (0.45, 0.45, 0.10)


@is_data_generator("imbalanced_multiclass_labels")
def generate_imbalanced_multiclass_data_labels(
    output_path: Path,
    *,
    class_proportions: Sequence[float] = _IMBALANCED_MULTICLASS_PROPORTIONS,
    write_to_file: bool = True,
) -> pd.DataFrame:
    """
    Labels whose two largest classes are equally sized, while a third class is a small minority. The imbalance is
    only visible when the minority class is compared with the larger classes.
    """
    np.random.seed(defaults.SEED)
    entries = list()
    for label, proportion in enumerate(class_proportions):
        class_size = round(defaults.SAMPLE_SIZE * proportion)
        entries.extend([label] * class_size)

    np.random.shuffle(entries)
    df = pd.DataFrame(entries, columns=["y"])
    if write_to_file:
        df.to_csv(output_path, index=False)
    return df


@is_data_generator("unique_labels")
def generate_unique_data_labels(output_path: Path, write_to_file: bool = True):
    df = pd.DataFrame({"y": np.arange(defaults.SAMPLE_SIZE)})
    if write_to_file:
        df.to_csv(output_path, index=False)
    return df


@is_data_generator("imbalanced_string_labels")
def generate_imbalanced_string_data_labels(output_path: Path, write_to_file: bool = True):
    """The `imbalanced_binary_labels` with the classes 0 and 1 named "no" and "yes"."""
    df = generate_imbalanced_binary_data_labels(output_path, write_to_file=False)
    df["y"] = df["y"].map({0: "no", 1: "yes"})
    if write_to_file:
        df.to_csv(output_path, index=False)
    return df
