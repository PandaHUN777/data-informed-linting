"""
Guarantees of `DataFrame.filter`, which keeps the column labels (or index entries) that match `items`, `like`, or
`regex`. For a DataFrame, it filters the columns by default; filtering the index (`axis=0`, or any Series) depends on
the index entries, which are only known for a default index (see `index_lineage`).
"""

import re
from typing import Any

from dille.astroid_tools.kwargs.util import is_given
from dille.astroid_tools.static_values import resolve_static_value
from dille.guarantees.calculator import GuaranteeCalculationContext
from dille.guarantees.calculators.index_lineage import INDEX_PROPERTIES, Range, resolve_index_lineage
from dille.guarantees.calculators.index_lineage_helpers import inherit_index_property, subset_index_property
from dille.guarantees.calculators.subscript import is_series_subscript
from dille.guarantees.decorators import multi_guarantee
from dille.guarantees.definitions.pandas.core.frame.DataFrame.util import (
    get_dataframe_axis,
    get_method_endpoints,
    get_self,
    inherit_column_subset,
)
from dille.guarantees.non_derivable_guarantee import GuaranteeNotDerivableError

_FILTER_ENDPOINTS = get_method_endpoints(method="filter")
_COLUMN_STRUCTURE_PROPERTIES = ("columns", "column_count", "dtype")
_ROW_STRUCTURE_PROPERTIES = ("row_count", "shape")
_ROW_DEPENDENT_STATISTICS = ("nunique", "value_counts", "hasna", "spearman")
_ROW_DEPENDENT_PROPERTIES = (*_ROW_STRUCTURE_PROPERTIES, *_ROW_DEPENDENT_STATISTICS)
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


@multi_guarantee(
    guarantee_id="DF-0055",
    api_endpoints=_FILTER_ENDPOINTS,
    applies_to=_ROW_STRUCTURE_PROPERTIES,
    precondition=lambda context: not _filters_columns(context),
)
def dataframe_filter_rows(context: GuaranteeCalculationContext) -> Any:
    """
    Filtering along the index keeps the rows whose index entries match, which are only known for a default index: then,
    the number of kept rows is known.
    """
    kept_rows = _count_kept_rows(context)
    if kept_rows is None:
        raise GuaranteeNotDerivableError(
            context, reason="How many rows filtering along the index keeps depends on index entries that are not known"
        )
    if context.property_name == "row_count":
        return kept_rows
    column_count = context.state.property_resolver.get_property(node=get_self(context), property="column_count")
    shape = (kept_rows, column_count)
    return shape


@multi_guarantee(
    guarantee_id="DF-0109",
    api_endpoints=_FILTER_ENDPOINTS,
    applies_to=_ROW_DEPENDENT_STATISTICS,
    precondition=lambda context: not _filters_columns(context),
)
def dataframe_filter_rows_statistics(context: GuaranteeCalculationContext) -> Any:
    """
    If filtering along the index keeps every row (see DF-0055), every column is unchanged. Keeping a subset of the rows
    cannot introduce missing values, so a column without them has none. Other properties are not derivable.
    """
    kept_rows = _count_kept_rows(context)
    row_count = context.state.property_resolver.get_property(node=get_self(context), property="row_count")
    keeps_every_row = kept_rows is not None and kept_rows == row_count
    if keeps_every_row:
        prop = _inherit_kept_columns(context)
        return prop
    if context.property_name == "hasna" and not _has_missing_values(context, column=context.target_column):
        # Keeping a subset of the rows cannot introduce missing values.
        return False
    raise GuaranteeNotDerivableError(
        context, reason="Filtering along the index keeps the rows whose index entries match, which depends on the index entries"
    )


@multi_guarantee(
    guarantee_id="DF-0088",
    api_endpoints=_FILTER_ENDPOINTS,
    applies_to=INDEX_PROPERTIES,
)
def dataframe_filter_index(context: GuaranteeCalculationContext) -> Any:
    """Filtering the columns keeps every row; filtering the index keeps the rows whose index entries match."""
    df_self = get_self(context)
    if _filters_columns(context):
        index_property = inherit_index_property(context, data=df_self)
        return index_property
    index_property = subset_index_property(context, data=df_self)
    return index_property


def _has_missing_values(context: GuaranteeCalculationContext, *, column: Any) -> bool:
    # TODO: Some calculations return NumPy booleans, so the value is converted before comparing it by identity (#76).
    hasna = bool(context.state.property_resolver.get_property(node=get_self(context), property="hasna", column_name=column))
    return hasna


def _count_kept_rows(context: GuaranteeCalculationContext) -> int | None:
    """
    Counts the rows whose index entries match, which is only known for a default index (the entries `0, ..., n-1`).
    Like pandas, `items` keeps the distinct entries that exist, and `like` and `regex` match the entries as strings.
    """
    lineage = resolve_index_lineage(context, node=get_self(context))
    if not isinstance(lineage, Range):
        # The entries of other indexes are not known.
        return None
    entries = range(lineage.length)
    selector, pattern = _get_selector(context)
    if selector == "items":
        items = pattern if isinstance(pattern, list | tuple) else [pattern]
        kept_entries = {item for item in items if not isinstance(item, bool) and item in entries}
        kept_rows = len(kept_entries)
        return kept_rows
    if selector == "like":
        kept_rows = sum(1 for entry in entries if pattern in str(entry))
        return kept_rows
    matcher = re.compile(pattern)
    kept_rows = sum(1 for entry in entries if matcher.search(str(entry)) is not None)
    return kept_rows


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
    columns_are_filtered = axis == 1
    return columns_are_filtered


def _get_kept_columns(context: GuaranteeCalculationContext, *, columns: list[Any]) -> list[Any]:
    selector, pattern = _get_selector(context)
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


def _get_selector(context: GuaranteeCalculationContext) -> tuple[str, Any]:
    """Resolves which of `items`, `like`, or `regex` is given, and its value."""
    kwargs = context.state.node_kwarg_resolver.get(context.node)
    given = [selector for selector in _SELECTORS if is_given(kwargs, keyword=selector)]
    if len(given) != 1:
        raise TypeError("Keyword arguments `items`, `like`, or `regex` are mutually exclusive")
    selector = given[0]
    pattern = resolve_static_value(context.state.data_tracer, node=kwargs.get_node(keyword=selector))
    selection = (selector, pattern)
    return selection
