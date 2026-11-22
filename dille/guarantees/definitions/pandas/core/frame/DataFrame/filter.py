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
from dille.guarantees.calculators.index_lineage import Range, resolve_index_lineage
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
    precondition=lambda context: filters_columns(context),
)
def dataframe_filter_columns(context: GuaranteeCalculationContext) -> Any:
    """Every row is kept, and the kept columns are unchanged; their correlations only include the kept columns."""
    prop = _inherit_kept_columns(context)
    return prop


@multi_non_derivable_guarantee(
    guarantee_id="DF-0055",
    api_endpoints=_FILTER_ENDPOINTS,
    applies_to=_ROW_DEPENDENT_PROPERTIES,
    precondition=lambda context: not filters_columns(context) and not _is_derivable_index_filter(context),
    reason="Filtering along the index keeps the rows whose index entries match, which depends on the index entries",
)
def dataframe_filter_index() -> None:
    """The index entries are not known, so which rows remain is unknown."""


@multi_guarantee(
    guarantee_id="DF-0080",
    api_endpoints=_FILTER_ENDPOINTS,
    applies_to=_ROW_DEPENDENT_PROPERTIES,
    precondition=lambda context: not filters_columns(context) and _is_derivable_index_filter(context),
)
def dataframe_filter_known_index(context: GuaranteeCalculationContext) -> Any:
    """
    Filtering the entries of a default index keeps a known number of rows; if it keeps every row, every property is
    unchanged. Keeping a subset of the rows cannot introduce missing values.
    """
    df_self = get_self(context)
    kept_rows = _count_kept_rows(context)
    row_count = context.state.property_resolver.get_property(node=df_self, property="row_count")
    if context.property_name == "row_count" and kept_rows is not None:
        return kept_rows
    if context.property_name == "shape" and kept_rows is not None:
        column_count = context.state.property_resolver.get_property(node=df_self, property="column_count")
        shape = (kept_rows, column_count)
        return shape
    if kept_rows == row_count:
        prop = _inherit_kept_columns(context)
        return prop
    # Only `hasna` of a column without missing values is derivable for a subset of the rows.
    return False


def _is_derivable_index_filter(context: GuaranteeCalculationContext) -> bool:
    """
    Tests whether a property is derivable after filtering the index: the row structure for a default index, every
    property if every row is kept, and `hasna` if the column has no missing values. This never raises, so the
    preconditions that depend on it are complementary.
    """
    try:
        kept_rows = _count_kept_rows(context)
        row_count = context.state.property_resolver.get_property(node=get_self(context), property="row_count")
        if kept_rows is not None and (context.property_name in ("row_count", "shape") or kept_rows == row_count):
            return True
        if context.property_name != "hasna":
            # Other properties of a subset of the rows are not derivable.
            return False
        hasna = context.state.property_resolver.get_property(
            node=get_self(context), property="hasna", column_name=context.target_column
        )
    except Exception:
        # A property that cannot be resolved is not derivable.
        return False
    is_derivable = hasna is False
    return is_derivable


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
    if filters_columns(context):
        columns = _get_kept_columns(context, columns=columns)
    prop = inherit_column_subset(context, data=df_self, columns=columns)
    return prop


def filters_columns(context: GuaranteeCalculationContext) -> bool:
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
