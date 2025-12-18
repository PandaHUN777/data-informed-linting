from collections.abc import Mapping
from typing import Type, Any

from pandas.core.base import PandasObject
from pandas import Series, DataFrame, Index

from dille.util.serialization.object_proxy import FilteredObjectProxy


class PandasObjectProxy(FilteredObjectProxy):
    def _get_object_proxy_type(self, value) -> Type:
        if is_supported_pandas_object(value):
            return get_pandas_object_proxy_type(value)
        return self.__class__


class PandasDataFrameObjectProxy(PandasObjectProxy):
    """
    Helper class for `pandas.DataFrame` filtering out some attributes
    that trigger infinite recursions.
    """

    def _setup(self):
        self._blacklist = {"T", "at", "iat", "array", "data", "parents"}


class PandasSeriesObjectProxy(PandasObjectProxy):
    """
    Helper class for `pandas.Series` filtering out some attributes
    that trigger infinite recursions.
    """

    def _setup(self):
        self._blacklist = {"T", "at", "iat", 'axes'}


class PandasIndexObjectProxy(PandasObjectProxy):
    def _setup(self):
        self._blacklist = {"T"}


_TYPE_TO_PROXY_MAPPING: Mapping[str, FilteredObjectProxy] = {
    'pandas.core.frame.DataFrame': PandasDataFrameObjectProxy,
    'pandas.core.series.Series': PandasSeriesObjectProxy,
    'pandas.core.indexes.base.Index': PandasIndexObjectProxy
}


def _get_type_as_key(obj: Any) -> str:
    obj_type = type(obj)
    key = f'{obj_type.__module__}.{obj_type.__name__}'
    return key


def is_supported_pandas_object(obj: Any | PandasObject) -> bool:
    key = _get_type_as_key(obj)
    is_supported = key in _TYPE_TO_PROXY_MAPPING
    return is_supported


def get_pandas_object_proxy_type(obj: PandasObject):
    key = _get_type_as_key(obj)
    if not is_supported_pandas_object(obj):
        raise NotImplementedError(
            f"Passed a non-supported pandas object of type {key}")
    proxy_obj_constr = _TYPE_TO_PROXY_MAPPING[key]
    return proxy_obj_constr


def build_pandas_object_proxy_from(obj: PandasObject):
    """
    Factory method to build `PandasObjectProxy` objects using supported types.
    Raises `NotImplementedError` when the type is not supported.
    """
    if not is_supported_pandas_object(obj):
        raise NotImplementedError(
            f"Passed a non-supported pandas object of type {type(obj)}")
    proxy_obj_constr = get_pandas_object_proxy_type(obj)
    proxy_obj = proxy_obj_constr(obj=obj)
    return proxy_obj
