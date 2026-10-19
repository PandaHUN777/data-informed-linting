from __future__ import annotations

from collections.abc import Mapping
from importlib import import_module
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from dille.base.config_loading import DatasetApiConflictCheckerConfig
    from dille.data_loading.base_pandas_loader import BasePandasReadCSVPropertyCalculator

_CSV_DATA_LOADERS: Mapping[str, tuple[str, str]] = {
    "complete_dataset": ("dille.data_loading.csv_loaders.complete_dataset", "CompleteDatasetCalculator"),
    "precomputed": ("dille.data_loading.csv_loaders.precomputed", "PrecomputedCalculator"),
    "rapid_csv": ("dille.data_loading.csv_loaders.rapid_csv", "RapidCSVCalculator"),
    "sampled_dataset": ("dille.data_loading.csv_loaders.sampled_dataset", "SampledDatasetCalculator"),
}


def get_csv_loader_from_config(
    config: DatasetApiConflictCheckerConfig,
) -> BasePandasReadCSVPropertyCalculator:
    loader_path = _CSV_DATA_LOADERS.get(config.data_backend)
    if loader_path is None:
        raise NotImplementedError(f"Could not find data backend for {config.data_backend}")

    module_name, class_name = loader_path
    loader_module = import_module(module_name)
    loader_type = getattr(loader_module, class_name)
    return loader_type(config)
