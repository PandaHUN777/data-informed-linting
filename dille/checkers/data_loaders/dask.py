"""
Implements the supported data loading methods for the pandas library.
"""

import astroid
import dask
from collections.abc import Mapping, Callable

import dask.dataframe


def pandas_read_csv(call_node: astroid.Call) -> dask.dataframe.DataFrame:
    pass


SUPPORTED_DASK: Mapping[str, Callable[[astroid.Call], dask.dataframe.DataFrame]] = {
    'pandas.read_csv': pandas_read_csv
}
