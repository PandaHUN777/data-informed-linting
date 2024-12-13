"""
Stores the supported data loading methods.
"""

import astroid
from collections.abc import Mapping, Callable
from typing import Any

from dille.config import get_config, ConfigKeys


def get_supported_loaders() -> Mapping[str, Callable[[astroid.Call], Any]]:
    config = get_config()
    data_backend = config[ConfigKeys.DataBackend.value]
    match (data_backend):
        case "pandas":
            from dille.checkers.data_loaders.pandas import SUPPORTED_PANDAS

            return SUPPORTED_PANDAS
        case "dask":
            from dille.checkers.data_loaders.dask import SUPPORTED_DASK

            return SUPPORTED_DASK
        case "rapid_csv":
            from dille.checkers.data_loaders.rapid_csv import SUPPORTED_RAPID_CSV

            return SUPPORTED_RAPID_CSV
        case _:
            raise ValueError(f"Invalid data backend '{data_backend}'.")
