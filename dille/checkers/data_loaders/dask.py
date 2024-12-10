"""
Implements the supported data loading methods for the pandas library.
"""

import astroid
import dask


def pandas_read_csv(call_node: astroid.Call) -> dask.DataFrame:
    pass
