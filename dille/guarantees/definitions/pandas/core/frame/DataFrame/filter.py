"""
Guarantees of `DataFrame.filter`, which keeps the labels that match `items`, `like`, or `regex`. For a DataFrame, it
filters the columns by default; filtering the index (`axis=0`, or any Series) depends on the index labels.
"""

import re
from typing import Any

from dille.astroid_tools.kwargs.util import is_given
from dille.astroid_tools.static_values import resolve_static_value
from dille.guarantees.calculator import GuaranteeCalculationContext
from dille.guarantees.calculators.subscript import is_series_subscript
from dille.guarantees.decorators import multi_guarantee, multi_non_derivable_guarantee
from dille.guarantees.definitions.pandas.core.frame.DataFrame.util import (
    get_dataframe_axis,
    get_method_endpoints,
    get_self,
    inherit_column_subset,
)

_FILTER_ENDPOINTS = get_method_endpoints(method="filter")
_COLUMN_STRUCTURE_PROPERTIES = ("columns", "column_count", "dtype")
_ROW_DEPENDENT_PROPERTIES = ("row_count", "shape", "nunique", "value_counts", "hasna", "spearman")
_SELECTORS = ("items", "like", "regex")


@multi_guarantee(
    guarantee_id="DF-0045",
    api_endpoints=_FILTER_ENDPOINTS,
    applies_to=_COLUMN_STRUCTURE_PROPERTIES,
)
def dataframe_filter_column_structure(context: GuaranteeCalculationContext) -> Any:
    """
    `items` keeps the listed columns that exist, in the order of `items`; `like` and `regex` keep the columns whose
    label contains the substring or matches the pattern, in their original order. Filtering the index keeps every column.
    """
    prop = _inherit_kept_columns(context)
    return prop


@multi_guarantee(
    guarantee_id="DF-0046",
    api_endpoints=_FILTER_ENDPOINTS,
    applies_to=_ROW_DEPENDENT_PROPERTIES,
    precondition=lambda context: _filters_columns(context),
)
def dataframe_filter_columns(context: GuaranteeCalculationContext) -> Any:
    """Every row is kept, and the kept columns are unchanged; their correlations only include the kept columns."""
    prop = _inherit_kept_columns(context)
    return prop


@multi_non_derivable_guarantee(
    guarantee_id="DF-0055",
    api_endpoints=_FILTER_ENDPOINTS,
    applies_to=_ROW_DEPENDENT_PROPERTIES,
    precondition=lambda context: not _filters_columns(context),
    reason="Filtering along the index keeps the rows whose index labels match, which depends on the index labels",
)
def dataframe_filter_index() -> None:
    """The index is not tracked, so which rows remain is unknown."""


def _inherit_kept_columns(context: GuaranteeCalculationContext) -> Any:
    df_self = get_self(context)
    self_columns = context.state.property_resolver.get_property(node=df_self, property="columns")
    columns = list(self_columns)
    if _filters_columns(context):
        columns = _get_kept_columns(context, columns=columns)
    prop = inherit_column_subset(context, data=df_self, columns=columns)
    return prop


def _filters_columns(context: GuaranteeCalculationContext) -> bool:
    """A DataFrame is filtered along its columns by default; a Series has only an index."""
    kwargs = context.state.node_kwarg_resolver.get(context.node)
    df_self = get_self(context)
    is_series = is_series_subscript(context, node=df_self)
    if is_series:
        # A Series is always filtered along its index.
        return False
    has_axis = is_given(kwargs, keyword="axis")
    if not has_axis:
        # A DataFrame is filtered along its columns by default.
        return True
    axis = get_dataframe_axis(kwargs)
    filters_columns = axis == 1
    return filters_columns


def _get_kept_columns(context: GuaranteeCalculationContext, *, columns: list[Any]) -> list[Any]:
    kwargs = context.state.node_kwarg_resolver.get(context.node)
    given = [selector for selector in _SELECTORS if is_given(kwargs, keyword=selector)]
    if len(given) != 1:
        raise TypeError("Keyword arguments `items`, `like`, or `regex` are mutually exclusive")
    selector = given[0]
    pattern = resolve_static_value(context.state.data_tracer, node=kwargs.get_node(keyword=selector))
    if selector == "items":
        items = pattern if isinstance(pattern, list | tuple) else [pattern]
        kept_columns = [item for item in items if item in columns]
        return kept_columns
    if selector == "like":
        kept_columns = [column for column in columns if pattern in str(column)]
        return kept_columns
    matcher = re.compile(pattern)
    kept_columns = [column for column in columns if matcher.search(str(column)) is not None]
    return kept_columns
