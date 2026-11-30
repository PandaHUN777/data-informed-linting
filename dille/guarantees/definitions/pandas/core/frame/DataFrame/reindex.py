"""
Guarantees of `DataFrame.reindex`, which conforms the frame to the given column labels or index. Along the columns
(`columns=`, or `labels` with `axis=1`), existing columns are kept, and new columns are filled with `fill_value` (NaN by
default). Along the rows (`index=`, or `labels` along the rows), the result has exactly the given index: the rows of the
frame with those entries, and new rows for entries that the frame lacks. The given index must be the index of a traced
frame (`X.index`) or a literal list; how it relates to the index of the frame follows from the `index_lineage` property.
"""

import math
from dataclasses import dataclass
from typing import Any

import astroid.nodes as nodes

from dille.astroid_tools.kwargs.enriched_kwargs import EnrichedKwargs
from dille.astroid_tools.kwargs.util import is_given
from dille.astroid_tools.static_values import resolve_static_value
from dille.guarantees.calculator import GuaranteeCalculationContext
from dille.guarantees.calculators.index_lineage import (
    INDEX_NAME,
    INDEX_PROPERTIES,
    IndexLineage,
    Range,
    RowMapping,
    SizedIndex,
    Unknown,
    align_indexes,
    get_origin,
    is_index_attribute,
    resolve_index_name,
    resolve_sized_index,
)
from dille.guarantees.calculators.index_lineage_helpers import calculate_aligned_column_property, inherit_index_property
from dille.guarantees.calculators.value_mapping import is_missing_value
from dille.guarantees.decorators import multi_guarantee
from dille.guarantees.definitions.pandas.core.frame.DataFrame.util import get_dataframe_axis, get_method_endpoints, get_self
from dille.guarantees.guarantee_not_implemented_error import GuaranteeNotImplementedError
from dille.guarantees.non_derivable_guarantee import GuaranteeNotDerivableError
from dille.guarantees.util import fill_undefined_correlations, select_target_columns

_REINDEX_ENDPOINTS = get_method_endpoints(method="reindex")
_UNSUPPORTED_OPTIONS = ("method", "level", "limit", "tolerance")


@dataclass(frozen=True)
class ReindexedRows:
    """The index that `reindex` conforms the frame to, its number of entries, and how the rows of the frame map to it."""

    lineage: IndexLineage
    row_count: int | None
    mapping: RowMapping


@multi_guarantee(
    guarantee_id="DF-0056",
    api_endpoints=_REINDEX_ENDPOINTS,
    applies_to=("columns", "column_count"),
)
def dataframe_reindex_columns(context: GuaranteeCalculationContext) -> Any:
    """The result has exactly the given column labels; reindexing only the rows keeps every column."""
    columns = _get_result_columns(context)
    if context.property_name == "column_count":
        column_count = len(columns)
        return column_count
    target_columns = select_target_columns(context, columns)
    return target_columns


@multi_guarantee(
    guarantee_id="DF-0106",
    api_endpoints=_REINDEX_ENDPOINTS,
    applies_to=("row_count", "shape"),
)
def dataframe_reindex_rows(context: GuaranteeCalculationContext) -> Any:
    """The result has one row per entry of the given index; reindexing only the columns keeps every row."""
    row_count = _get_row_count(context, reindexed_rows=_get_reindexed_rows(context))
    if context.property_name == "row_count":
        return row_count
    columns = _get_result_columns(context)
    if context.target_column is None:
        shape = (row_count, len(columns))
        return shape
    if context.target_column not in columns:
        raise KeyError(f"Column {context.target_column!r} is not part of the result")
    column_shape = (row_count,)
    return column_shape


@multi_guarantee(
    guarantee_id="DF-0107",
    api_endpoints=_REINDEX_ENDPOINTS,
    applies_to=("nunique", "value_counts", "hasna"),
)
def dataframe_reindex_column_statistics(context: GuaranteeCalculationContext) -> Any:
    """
    A kept column keeps its values in the kept rows: its statistics are unchanged if the rows are, and if rows are only
    added, the added rows hold `fill_value` (NaN by default, which statistics disregard). A new column holds `fill_value`
    in every row: without it, it is all-NaN (`nunique` 0, `hasna` True).
    """
    df_self = get_self(context)
    reindexed_rows = _get_reindexed_rows(context)
    if _is_new_column(context):
        row_count = _get_row_count(context, reindexed_rows=reindexed_rows)
        prop = _calculate_new_column_statistic(context, row_count=row_count)
        return prop
    if reindexed_rows is None:
        # Reindexing only the columns keeps every row of a kept column.
        prop = context.state.property_resolver.get_property(
            node=df_self, property=context.property_name, column_name=context.target_column
        )
        return prop
    _check_fill_value(context, mapping=reindexed_rows.mapping)
    prop = calculate_aligned_column_property(
        context, data=df_self, column=context.target_column, mapping=reindexed_rows.mapping
    )
    return prop


@multi_guarantee(
    guarantee_id="DF-0108",
    api_endpoints=_REINDEX_ENDPOINTS,
    applies_to=("spearman",),
)
def dataframe_reindex_spearman(context: GuaranteeCalculationContext) -> Any:
    """
    A kept column keeps its correlations with the kept columns as long as every row of the frame remains: added rows are
    missing values, which correlations disregard. A new column holds a single value (or none), so it has no variance and
    its correlations are undefined (see `fill_undefined_correlations`).
    """
    columns = _get_result_columns(context)
    if _is_new_column(context):
        # A constant column has no variance, so its correlations are undefined.
        new_correlations = fill_undefined_correlations(dict(), columns=columns)
        return new_correlations
    reindexed_rows = _get_reindexed_rows(context)
    if reindexed_rows is not None:
        _check_fill_value(context, mapping=reindexed_rows.mapping)
    if reindexed_rows is not None and reindexed_rows.mapping.is_injective is not True:
        raise GuaranteeNotDerivableError(context, reason="Which rows of the frame remain is not known")
    correlations = context.state.property_resolver.get_property(
        node=get_self(context), property="spearman", column_name=context.target_column
    )
    reindexed_correlations = fill_undefined_correlations(correlations, columns=columns)
    return reindexed_correlations


@multi_guarantee(
    guarantee_id="DF-0094",
    api_endpoints=_REINDEX_ENDPOINTS,
    applies_to=INDEX_PROPERTIES,
)
def dataframe_reindex_index(context: GuaranteeCalculationContext) -> Any:
    """
    Reindexing the columns keeps the index. Reindexing the rows gives exactly the given index: that of a traced frame
    (`X.index`, including its name), or a literal list, which pandas names after the index of the frame.
    """
    df_self = get_self(context)
    target_index = _get_target_index_value(context)
    if target_index is None:
        index_property = inherit_index_property(context, data=df_self)
        return index_property
    if context.property_name == INDEX_NAME and is_index_attribute(target_index):
        name = resolve_index_name(context, node=target_index.expr)
        return name
    if context.property_name == INDEX_NAME:
        name = resolve_index_name(context, node=df_self)
        return name
    reindexed_rows = _get_reindexed_rows(context)
    lineage = reindexed_rows.lineage
    return lineage


def _get_reindexed_rows(context: GuaranteeCalculationContext) -> ReindexedRows | None:
    """
    Relates the rows of the frame to the given index, or returns `None` if only the columns are reindexed. The result has
    the given index, like a left join of the given index with the frame; pandas raises if the index of the frame has
    duplicate entries.
    """
    kwargs = context.state.node_kwarg_resolver.get(context.node)
    _check_options(kwargs)
    keyword = _get_target_index_keyword(kwargs)
    if keyword is None:
        # Only the columns are reindexed.
        return None
    target_value = kwargs.get_value(keyword=keyword)
    target = _resolve_target_index(context, target_value=target_value)
    frame = resolve_sized_index(context, node=get_self(context))
    if isinstance(frame.lineage, Range) and isinstance(target_value, nodes.List | nodes.Tuple):
        mapping = _map_range_to_literal_index(context, frame=frame.lineage, entries=target_value)
        reindexed_rows = ReindexedRows(lineage=target.lineage, row_count=target.row_count, mapping=mapping)
        return reindexed_rows
    alignment = align_indexes([target, frame], how="left", origin=get_origin(context))
    reindexed_rows = ReindexedRows(lineage=target.lineage, row_count=target.row_count, mapping=alignment.inputs[1])
    return reindexed_rows


def _get_target_index_value(context: GuaranteeCalculationContext) -> nodes.NodeNG | None:
    """Returns the index that the frame is reindexed to, or `None` if only the columns are reindexed."""
    kwargs = context.state.node_kwarg_resolver.get(context.node)
    keyword = _get_target_index_keyword(kwargs)
    if keyword is None:
        # Only the columns are reindexed.
        return None
    target_value = kwargs.get_value(keyword=keyword)
    return target_value


def _get_target_index_keyword(kwargs: EnrichedKwargs) -> str | None:
    if is_given(kwargs, keyword="index"):
        # `index` always holds the new index.
        return "index"
    reindexes_rows = is_given(kwargs, keyword="labels") and get_dataframe_axis(kwargs) == 0
    if reindexes_rows:
        # `labels` holds the new index along the rows.
        return "labels"
    # Only the columns are reindexed.
    return None


def _resolve_target_index(context: GuaranteeCalculationContext, *, target_value: nodes.NodeNG) -> SizedIndex:
    """Resolves the given index: the index of a traced frame, or a literal list of entries."""
    if is_index_attribute(target_value):
        target = resolve_sized_index(context, node=target_value.expr)
        return target
    if not isinstance(target_value, nodes.List | nodes.Tuple):
        raise GuaranteeNotImplementedError(f"Reindexing the rows to `{target_value.as_string()}` is not supported")
    values = list(resolve_static_value(context.state.data_tracer, node=target_value))
    is_default_index = all(type(value) is int and value == position for position, value in enumerate(values))
    lineage = Range(length=len(values)) if is_default_index else Unknown()
    target = SizedIndex(lineage=lineage, row_count=len(values))
    return target


def _map_range_to_literal_index(
    context: GuaranteeCalculationContext, *, frame: Range, entries: nodes.List | nodes.Tuple
) -> RowMapping:
    """
    Literal entries select the rows of a default index that they contain (once per occurrence), and add a row for every
    other entry. Every row of the frame remains exactly once if every entry of its index occurs exactly once, and no row
    is added if every literal entry exists.
    """
    values = list(resolve_static_value(context.state.data_tracer, node=entries))
    has_comparable_entries = all(type(value) is int or isinstance(value, str) for value in values)
    if not has_comparable_entries:
        # pandas may match other entries (e.g., `1.0`) to the integers of a default index.
        raise GuaranteeNotImplementedError("Reindexing a default index to entries other than integers or strings")
    existing = [value for value in values if type(value) is int and 0 <= value < frame.length]
    is_injective = len(existing) == frame.length and len(set(existing)) == frame.length
    is_surjective = len(existing) == len(values)
    mapping = RowMapping(is_injective=is_injective, is_surjective=is_surjective)
    return mapping


def _get_row_count(context: GuaranteeCalculationContext, *, reindexed_rows: ReindexedRows | None) -> int:
    if reindexed_rows is None:
        row_count = context.state.property_resolver.get_property(node=get_self(context), property="row_count")
        return row_count
    if reindexed_rows.row_count is None:
        raise GuaranteeNotDerivableError(context, reason="The number of entries of the given index is not known")
    row_count = reindexed_rows.row_count
    return row_count


def _check_fill_value(context: GuaranteeCalculationContext, *, mapping: RowMapping) -> None:
    """A kept column holds `fill_value` in the added rows, which is only supported if it is NaN (the default)."""
    kwargs = context.state.node_kwarg_resolver.get(context.node)
    if is_given(kwargs, keyword="fill_value") and mapping.is_surjective is not True:
        raise GuaranteeNotImplementedError("Rows that are added with a `fill_value` are not supported")


def _check_options(kwargs: EnrichedKwargs) -> None:
    for option in _UNSUPPORTED_OPTIONS:
        if is_given(kwargs, keyword=option):
            raise GuaranteeNotImplementedError(f"reindex guarantees do not support `{option}`")


def _get_result_columns(context: GuaranteeCalculationContext) -> list[Any]:
    """Returns the columns of the result: the given column labels, or the columns of the frame."""
    existing_columns = list(context.state.property_resolver.get_property(node=get_self(context), property="columns"))
    columns = _get_new_columns(context, existing_columns=existing_columns)
    return columns


def _is_new_column(context: GuaranteeCalculationContext) -> bool:
    """
    Tests whether the target column is new, as the frame lacks it. A column that is not part of the result (e.g., because
    reindexing the columns drops it) raises a `KeyError`.
    """
    existing_columns = list(context.state.property_resolver.get_property(node=get_self(context), property="columns"))
    columns = _get_new_columns(context, existing_columns=existing_columns)
    if context.target_column not in columns:
        raise KeyError(f"Column {context.target_column!r} is not part of the result")
    is_new = context.target_column not in existing_columns
    return is_new


def _get_new_columns(context: GuaranteeCalculationContext, *, existing_columns: list[Any]) -> list[Any]:
    kwargs = context.state.node_kwarg_resolver.get(context.node)
    _check_options(kwargs)
    has_columns = is_given(kwargs, keyword="columns")
    reindexes_columns = has_columns or (is_given(kwargs, keyword="labels") and get_dataframe_axis(kwargs) == 1)
    if not reindexes_columns:
        # Only the rows are reindexed, which keeps every column.
        return existing_columns
    keyword = "columns" if has_columns else "labels"
    labels = resolve_static_value(context.state.data_tracer, node=kwargs.get_node(keyword=keyword))
    if not isinstance(labels, list | tuple):
        raise GuaranteeNotImplementedError(f"reindex guarantees require a list of column labels, received {labels!r}")
    if len(set(existing_columns)) != len(existing_columns):
        raise ValueError("cannot reindex on an axis with duplicate labels")
    columns = list(labels)
    return columns


def _calculate_new_column_statistic(context: GuaranteeCalculationContext, *, row_count: int) -> Any:
    """A new column holds `fill_value` (NaN by default) in every row."""
    kwargs = context.state.node_kwarg_resolver.get(context.node)
    fill_value = math.nan
    if not kwargs.is_default_kwarg(keyword="fill_value"):
        fill_value = resolve_static_value(context.state.data_tracer, node=kwargs.get_node(keyword="fill_value"))
    is_missing = is_missing_value(fill_value)
    match context.property_name:
        case "nunique":
            prop = 0 if is_missing or row_count == 0 else 1
        case "value_counts":
            prop = dict() if is_missing or row_count == 0 else dict([(fill_value, row_count)])
        case "hasna":
            prop = is_missing and row_count > 0
        case _:
            raise ValueError(f"The statistic {context.property_name!r} of a new column is not supported")
    return prop
