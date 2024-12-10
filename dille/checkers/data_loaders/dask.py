"""
Implements the supported data loading methods for the pandas library.
"""

import astroid
import dask
from collections.abc import Mapping, Callable

import dask.dataframe as dd
from dille.config import get_setting, ConfigKeys


def pandas_read_csv(call_node: astroid.Call) -> dd.DataFrame:
    args = [arg.value for arg in call_node.args]
    kwargs = {kw.arg: kw.value.value for kw in call_node.keywords}

    dask_sample = get_setting(ConfigKeys.DaskSample)
    df = dd.read_csv(*args, sample=dask_sample, **kwargs)
    return df


SUPPORTED_DASK: Mapping[str, Callable[[astroid.Call], dask.dataframe.DataFrame]] = {
    'pandas.read_csv': pandas_read_csv
}
