"""
Guarantees of `DataFrame.drop`, which removes columns by label, or rows by index entry. Which rows are removed depends
on the index, so only their number is derivable, and only when the index of the frame is tracked (see `index_lineage`)
and the removed entries are known: literal entries, or the index of a traced frame (`X.index`).
"""

from typing import Any

from dille.astroid_tools.kwargs.util import get_const_or_sequence, is_given
from dille.astroid_tools.static_values import resolve_static_value
from dille.guarantees.calculator import GuaranteeCalculationContext
from dille.guarantees.calculators.basics import inherit_property
from dille.guarantees.calculators.index_lineage import (
    INDEX_PROPERTIES,
    Range,
    TrackedIndex,
    contains,
    is_index_attribute,
    resolve_sized_index,
)
from dille.guarantees.calculators.index_lineage_helpers import inherit_index_property, subset_index_property
from dille.guarantees.calculators.shadow_properties.annotations import COLUMN_STATISTIC_TAG, CORRELATION_TAG
from dille.guarantees.calculators.shadow_properties.registry import load_shadow_properties
from dille.guarantees.decorators import multi_guarantee, multi_non_derivable_guarantee
from dille.guarantees.definitions.pandas.core.frame.DataFrame.util import (
    get_dataframe_axis,
    get_method_endpoints,
    get_self,
    inherit_column_subset,
)
from dille.guarantees.guarantee_not_implemented_error import GuaranteeNotImplementedError
from dille.guarantees.non_derivable_guarantee import GuaranteeNotDerivableError

_DROP_ENDPOINTS = get_method_endpoints(method="drop")
_ROW_STRUCTURE_PROPERTIES = ("row_count", "shape")
_SHADOW_PROPERTIES = load_shadow_properties()
_COLUMN_STATISTICS = tuple(name for name, prop in _SHADOW_PROPERTIES.items() if COLUMN_STATISTIC_TAG in prop.tags)
_CORRELATION_PROPERTIES = tuple(name for name, prop in _SHADOW_PROPERTIES.items() if CORRELATION_TAG in prop.tags)
# The statistics that removing rows changes; `hasna` is guaranteed separately, as it is known when there are none.
_ROW_DEPENDENT_STATISTICS = (*(name for name in _COLUMN_STATISTICS if name != "hasna"), *_CORRELATION_PROPERTIES)
_ROW_DEPENDENT_PROPERTIES = (*_ROW_STRUCTURE_PROPERTIES, *_ROW_DEPENDENT_STATISTICS)


@multi_guarantee(
    guarantee_id="DF-0006",
    api_endpoints=_DROP_ENDPOINTS,
    applies_to=("columns", "column_count", "dtype"),
)
def dataframe_drop_columns(context: GuaranteeCalculationContext) -> Any:
    """Calculates the `columns`, `column_count`, or `dtype` after `DataFrame.drop`, which keeps the other columns as is."""
    remaining_columns = _get_remaining_columns(context)
    df_self = get_self(context)
    prop = inherit_column_subset(context, data=df_self, columns=remaining_columns)
    return prop


@multi_guarantee(
    guarantee_id="DF-0014",
    api_endpoints=_DROP_ENDPOINTS,
    applies_to=_ROW_DEPENDENT_PROPERTIES,
    precondition=lambda context: not _removes_rows(context),
)
def dataframe_drop_column_property(context: GuaranteeCalculationContext) -> Any:
    """
    Calculates a property after `DataFrame.drop` removes columns only. Every row is kept, so the remaining columns are
    unchanged; only their correlations no longer include the dropped columns.
    """
    remaining_columns = _get_remaining_columns(context)
    df_self = get_self(context)
    prop = inherit_column_subset(context, data=df_self, columns=remaining_columns)
    return prop


@multi_non_derivable_guarantee(
    guarantee_id="DF-0015",
    api_endpoints=_DROP_ENDPOINTS,
    applies_to=_ROW_DEPENDENT_STATISTICS,
    precondition=lambda context: _removes_rows(context),
    reason="Rows are removed by index entry, which selects rows that depend on the index (e.g., `df.drop(df[mask].index)`)",
)
def dataframe_drop_rows() -> None:
    """
    Which rows are removed depends on the index entries and often on the data itself. Only how many rows are removed can
    be known (see DF-0079).
    """


@multi_guarantee(
    guarantee_id="DF-0079",
    api_endpoints=_DROP_ENDPOINTS,
    applies_to=_ROW_STRUCTURE_PROPERTIES,
    precondition=lambda context: _removes_rows(context),
)
def dataframe_drop_row_structure(context: GuaranteeCalculationContext) -> Any:
    """
    Removing rows by index entry from a frame with a tracked (and thus unique) index removes one row per distinct entry.
    With `errors="raise"` (the default), every entry must exist, so the distinct entries are counted. With
    `errors="ignore"`, only the entries that exist are counted, which is known for a default index or for an index that
    the frame provably contains. Otherwise, how many rows are removed is not derivable.
    """
    removed_rows = _get_removed_row_count(context)
    if removed_rows is None:
        raise GuaranteeNotDerivableError(
            context, reason="How many rows are removed by index entry depends on index entries that are not known"
        )
    df_self = get_self(context)
    row_count = context.state.property_resolver.get_property(node=df_self, property="row_count")
    remaining_rows = row_count - removed_rows
    if context.property_name == "row_count":
        return remaining_rows
    remaining_columns = _get_remaining_columns(context)
    shape = (remaining_rows, len(remaining_columns))
    return shape


@multi_guarantee(
    guarantee_id="DF-0016",
    api_endpoints=_DROP_ENDPOINTS,
    applies_to=("hasna",),
)
def dataframe_drop_hasna(context: GuaranteeCalculationContext) -> bool:
    """
    Removing columns or rows cannot introduce missing values. Which missing values remain after removing rows depends on
    which rows are removed, so it is only known when there were none.
    """
    remaining_columns = _get_remaining_columns(context)
    if context.target_column not in remaining_columns:
        raise KeyError(f"Column {context.target_column!r} is not part of the result")
    hasna = inherit_property(context, data_parameter="self")
    if not hasna:
        # Removing columns or rows cannot introduce missing values.
        return False
    rows_are_removed = _removes_rows(context)
    if rows_are_removed:
        raise GuaranteeNotDerivableError(
            context, reason="Which missing values remain depends on the rows that are removed, which are selected by index"
        )
    # Every row is kept, so the missing values of this column remain.
    return True


@multi_non_derivable_guarantee(
    guarantee_id="DF-0017",
    api_endpoints=_DROP_ENDPOINTS,
    applies_to=("vif",),
    reason="VIF regresses every column on all other columns, so removing columns or rows changes every VIF",
)
def dataframe_drop_vif() -> None:
    """The VIF of a column depends on the joint distribution of all columns."""


@multi_guarantee(
    guarantee_id="DF-0084",
    api_endpoints=_DROP_ENDPOINTS,
    applies_to=INDEX_PROPERTIES,
)
def dataframe_drop_index(context: GuaranteeCalculationContext) -> Any:
    """Removing rows by index entry keeps the other rows with their entries; removing only columns keeps every row."""
    df_self = get_self(context)
    if _removes_rows(context):
        index_property = subset_index_property(context, data=df_self)
        return index_property
    index_property = inherit_index_property(context, data=df_self)
    return index_property


def _removes_rows(context: GuaranteeCalculationContext) -> bool:
    """Tests whether a `DataFrame.drop` call removes rows: through `index`, or through `labels` along the rows."""
    kwargs = context.state.node_kwarg_resolver.get(context.node)
    has_index = is_given(kwargs, keyword="index")
    if has_index:
        # `index` always selects rows.
        return True
    has_labels = is_given(kwargs, keyword="labels")
    if not has_labels:
        # Without `index` or `labels`, only `columns` can be removed.
        return False
    axis = get_dataframe_axis(kwargs)
    rows_are_removed = axis == 0
    return rows_are_removed


def _get_removed_row_count(context: GuaranteeCalculationContext) -> int | None:
    """Counts the rows that removing rows by index entry removes, or returns `None` if their number is not known."""
    frame = resolve_sized_index(context, node=get_self(context))
    if not isinstance(frame.lineage, TrackedIndex):
        # An entry of an index with duplicate entries removes every row with that entry.
        return None
    kwargs = context.state.node_kwarg_resolver.get(context.node)
    keyword = "index" if is_given(kwargs, keyword="index") else "labels"
    entries = kwargs.get_value(keyword=keyword)
    must_exist = kwargs.get_const(keyword="errors") != "ignore"
    if is_index_attribute(entries):
        removed = resolve_sized_index(context, node=entries.expr)
        is_contained = must_exist or contains(frame.lineage, removed.lineage)
        # The entries of a tracked index are unique, so each removes one row.
        removed_rows = removed.row_count if isinstance(removed.lineage, TrackedIndex) and is_contained else None
        return removed_rows
    values = resolve_static_value(context.state.data_tracer, node=entries)
    distinct_values = set(values) if isinstance(values, list | tuple) else {values}
    if must_exist:
        removed_rows = len(distinct_values)
        return removed_rows
    if not isinstance(frame.lineage, Range):
        # Which literal entries exist is only known for a default index.
        return None
    removed_rows = sum(1 for value in distinct_values if _is_default_index_entry(value, length=frame.lineage.length))
    return removed_rows


def _is_default_index_entry(value: Any, *, length: int) -> bool:
    is_entry = isinstance(value, int | float) and not isinstance(value, bool) and value in range(length)
    return is_entry


def _get_remaining_columns(context: GuaranteeCalculationContext) -> list[Any]:
    """Calculates the columns that `DataFrame.drop` keeps, raising a `KeyError` for absent labels like pandas does."""
    df_self = get_self(context)
    self_columns = context.state.property_resolver.get_property(node=df_self, property="columns")
    columns = list(self_columns)
    dropped_columns = _get_dropped_columns(context)
    absent_columns = [column for column in dropped_columns if column not in columns]
    kwargs = context.state.node_kwarg_resolver.get(context.node)
    errors = kwargs.get_const(keyword="errors")
    if len(absent_columns) > 0 and errors != "ignore":
        raise KeyError(f"{absent_columns!r} not found in axis")
    remaining_columns = [column for column in columns if column not in dropped_columns]
    return remaining_columns


def _get_dropped_columns(context: GuaranteeCalculationContext) -> list[Any]:
    """Resolves the column labels that `DataFrame.drop` removes, from `columns` or from `labels` along the columns."""
    kwargs = context.state.node_kwarg_resolver.get(context.node)
    has_level = is_given(kwargs, keyword="level")
    if has_level:
        raise GuaranteeNotImplementedError("DataFrame.drop guarantees do not support `level`")
    has_columns = is_given(kwargs, keyword="columns")
    has_labels = is_given(kwargs, keyword="labels")
    if has_columns:
        keyword = "columns"
    elif has_labels:
        axis = get_dataframe_axis(kwargs)
        if axis != 1:
            # The labels select rows, so no columns are removed.
            dropped_columns = list()
            return dropped_columns
        keyword = "labels"
    else:
        # Only rows are removed, through `index`.
        dropped_columns = list()
        return dropped_columns
    labels = get_const_or_sequence(kwargs, keyword=keyword)
    if not isinstance(labels, list):
        # A single label, which must not be iterated (a string would be split into its characters).
        dropped_columns = [labels]
        return dropped_columns
    return labels
