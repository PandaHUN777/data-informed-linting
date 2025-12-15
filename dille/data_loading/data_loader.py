from collections.abc import Callable

import pandas as pd

from dille.config_loading import DatasetApiConflictCheckerConfig
from dille.guarantees.calculator import GuaranteeCalculationContext
from dille.data_loading.rapid_csv import PandasReadCSVLoader


def get_loader_from_config(config: DatasetApiConflictCheckerConfig) -> Callable[[GuaranteeCalculationContext], pd.DataFrame]:
    match(config.data_backend):
        case "rapid_csv":
            loader = PandasReadCSVLoader(config.sample_size)
            return loader.pandas_read_csv
        case _:
            raise NotImplementedError(
                f"Could not find data backend for {config.data_backend}")
