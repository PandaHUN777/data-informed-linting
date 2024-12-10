"""
Stores the supported data loading methods.
"""

import astroid
from collections.abc import Mapping, Callable
import pandas as pd

from dille.checkers.data_loaders.pandas import pandas_read_csv
from dille.config import get_config, ConfigKeys


def get_supported_loaders() -> Mapping[str, Callable[[astroid.Call], pd.DataFrame]]:
    config = get_config()
    data_lib = config[ConfigKeys.DataLibrary.value]
    match(data_lib):
        case 'pandas':
            return __SUPPORTED_PANDAS
        case 'dask':
            return __SUPPORTED_DASK
        case _:
            raise ValueError("Invalid {str(ConfigKeys)}")


__SUPPORTED_PANDAS: Mapping[str, Callable[[astroid.Call], pd.DataFrame]] = {
    'pandas.read_csv': pandas_read_csv
}


__SUPPORTED_DASK: Mapping[str, Callable[[astroid.Call], pd.DataFrame]] = {
    'pandas.read_csv': pandas_read_csv
}
