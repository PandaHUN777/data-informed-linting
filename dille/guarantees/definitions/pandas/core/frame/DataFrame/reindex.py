"""
Guarantees of `DataFrame.reindex` along the columns, which conforms the frame to the given column labels: existing
columns are kept, and new columns are filled with `fill_value` (NaN by default). Reindexing the rows depends on how the
index relates to the given labels, which requires the `index_lineage` property.
"""

import math
from typing import Any

from dille.astroid_tools.kwargs.util import is_given
from dille.astroid_tools.static_values import resolve_static_value
from dille.guarantees.calculator import GuaranteeCalculationContext
from dille.guarantees.calculators.value_mapping import is_missing_value
from dille.guarantees.decorators import multi_guarantee
from dille.guarantees.definitions.pandas.core.frame.DataFrame.util import (
    get_dataframe_axis,
    get_method_endpoints,
    get_self,
    inherit_column_subset,
)
from dille.guarantees.guarantee_not_implemented_error import GuaranteeNotImplementedError
from dille.guarantees.util import select_target_columns

_REINDEX_ENDPOINTS = get_method_endpoints(method="reindex")
_UNSUPPORTED_OPTIONS = ("method", "level", "limit", "tolerance")


@multi_guarantee(
    guarantee_id="DF-0056",
    api_endpoints=_REINDEX_ENDPOINTS,
    applies_to=("columns", "column_count", "row_count", "shape", "nunique", "value_counts", "hasna", "spearman"),
)
def dataframe_reindex_columns(context: GuaranteeCalculationContext) -> Any:
    """
    The result has exactly the given columns. Kept columns are unchanged, and new columns hold `fill_value` in every
    row: without it, they are all-NaN (`nunique` 0, `hasna` True). The correlations of and with new columns are NaN,
    as a constant column has no variance.
    """
    df_self = get_self(context)
    self_columns = context.state.property_resolver.get_property(node=df_self, property="columns")
    existing_columns = list(self_columns)
    columns = _get_new_columns(context, existing_columns=existing_columns)
    if context.property_name == "columns":
        target_columns = select_target_columns(context, columns)
        return target_columns
    if context.property_name == "column_count":
        column_count = len(columns)
        return column_count
    if context.property_name == "shape" and context.target_column is None:
        row_count = context.state.property_resolver.get_property(node=df_self, property="row_count")
        shape = (row_count, len(columns))
        return shape
    kept_columns = [column for column in columns if column in existing_columns]
    is_new_column = context.target_column is not None and context.target_column not in existing_columns
    if not is_new_column:
        prop = inherit_column_subset(context, data=df_self, columns=kept_columns)
        if context.property_name == "spearman":
            prop = {column: prop.get(column, math.nan) for column in columns}
        return prop
    if context.target_column not in columns:
        raise KeyError(f"Column {context.target_column!r} is not part of the result")
    row_count = context.state.property_resolver.get_property(node=df_self, property="row_count")
    prop = _calculate_new_column_property(context, columns=columns, row_count=row_count)
    return prop


def _get_new_columns(context: GuaranteeCalculationContext, *, existing_columns: list[Any]) -> list[Any]:
    kwargs = context.state.node_kwarg_resolver.get(context.node)
    for option in _UNSUPPORTED_OPTIONS:
        if is_given(kwargs, keyword=option):
            raise GuaranteeNotImplementedError(f"reindex guarantees do not support `{option}`")
    has_index = is_given(kwargs, keyword="index")
    has_columns = is_given(kwargs, keyword="columns")
    has_labels = is_given(kwargs, keyword="labels")
    reindexes_rows = has_index or (has_labels and get_dataframe_axis(kwargs) == 0)
    if reindexes_rows:
        raise GuaranteeNotImplementedError("Reindexing the rows requires the index_lineage property")
    keyword = "columns" if has_columns else "labels"
    labels = resolve_static_value(context.state.data_tracer, node=kwargs.get_node(keyword=keyword))
    if not isinstance(labels, list | tuple):
        raise GuaranteeNotImplementedError(f"reindex guarantees require a list of column labels, received {labels!r}")
    if len(set(existing_columns)) != len(existing_columns):
        raise ValueError("cannot reindex on an axis with duplicate labels")
    columns = list(labels)
    return columns


def _calculate_new_column_property(context: GuaranteeCalculationContext, *, columns: list[Any], row_count: int) -> Any:
    kwargs = context.state.node_kwarg_resolver.get(context.node)
    fill_value = math.nan
    if not kwargs.is_default_kwarg(keyword="fill_value"):
        fill_value = resolve_static_value(context.state.data_tracer, node=kwargs.get_node(keyword="fill_value"))
    is_missing = is_missing_value(fill_value)
    match context.property_name:
        case "row_count":
            prop = row_count
        case "shape":
            prop = (row_count,)
        case "nunique":
            prop = 0 if is_missing or row_count == 0 else 1
        case "value_counts":
            prop = dict() if is_missing or row_count == 0 else dict([(fill_value, row_count)])
        case "hasna":
            prop = is_missing and row_count > 0
        case "spearman":
            # A constant column has no variance, so its correlations are undefined.
            prop = {column: math.nan for column in columns}
        case _:
            raise ValueError(f"The reindex guarantee does not apply to property {context.property_name!r}")
    return prop
