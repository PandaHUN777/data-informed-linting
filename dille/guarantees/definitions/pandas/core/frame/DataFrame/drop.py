"""Guarantees of `DataFrame.drop`, which removes columns by label, or rows by index label."""

from typing import Any

from dille.astroid_tools.kwargs.util import get_const_or_sequence, is_given
from dille.guarantees.calculator import GuaranteeCalculationContext
from dille.guarantees.calculators.basics import inherit_property
from dille.guarantees.calculators.shadow_properties.annotations import COLUMN_STATISTIC_TAG, CORRELATION_TAG
from dille.guarantees.calculators.shadow_properties.registry import load_shadow_properties
from dille.guarantees.decorators import multi_guarantee, multi_non_derivable_guarantee
from dille.guarantees.definitions.pandas.core.frame.DataFrame.util import get_dataframe_axis, get_method_endpoints, get_self
from dille.guarantees.guarantee_not_implemented_error import GuaranteeNotImplementedError
from dille.guarantees.non_derivable_guarantee import GuaranteeNotDerivableError
from dille.guarantees.util import select_target_columns

_DROP_ENDPOINTS = get_method_endpoints(method="drop")
_SHADOW_PROPERTIES = load_shadow_properties()
_COLUMN_STATISTICS = tuple(name for name, prop in _SHADOW_PROPERTIES.items() if COLUMN_STATISTIC_TAG in prop.tags)
_CORRELATION_PROPERTIES = tuple(name for name, prop in _SHADOW_PROPERTIES.items() if CORRELATION_TAG in prop.tags)
# The properties that removing rows changes; `hasna` is guaranteed separately, as it is known when there are none.
_ROW_DEPENDENT_PROPERTIES = (
    "row_count",
    "shape",
    *(name for name in _COLUMN_STATISTICS if name != "hasna"),
    *_CORRELATION_PROPERTIES,
)


@multi_guarantee(
    guarantee_id="DF-0006",
    api_endpoints=_DROP_ENDPOINTS,
    applies_to=("columns", "column_count", "dtype"),
)
def dataframe_drop_columns(context: GuaranteeCalculationContext) -> Any:
    """Calculates the `columns`, `column_count`, or `dtype` after `DataFrame.drop`, which keeps the other columns as is."""
    remaining_columns = _get_remaining_columns(context)
    if context.property_name == "column_count":
        column_count = len(remaining_columns)
        return column_count
    if context.property_name == "columns":
        columns = select_target_columns(context, remaining_columns)
        return columns
    if context.target_column not in remaining_columns:
        raise KeyError(f"Column {context.target_column!r} is not part of the result")
    prop = inherit_property(context, data_parameter="self")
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
    if context.property_name == "row_count":
        prop = inherit_property(context, data_parameter="self")
        return prop
    if context.property_name == "shape" and context.target_column is None:
        df_self = get_self(context)
        row_count = context.state.property_resolver.get_property(node=df_self, property="row_count")
        shape = (row_count, len(remaining_columns))
        return shape
    if context.target_column not in remaining_columns:
        raise KeyError(f"Column {context.target_column!r} is not part of the result")
    prop = inherit_property(context, data_parameter="self")
    is_correlation = context.property_name in _CORRELATION_PROPERTIES
    if not is_correlation:
        return prop
    remaining_correlation = {column: value for column, value in prop.items() if column in remaining_columns}
    return remaining_correlation


@multi_non_derivable_guarantee(
    guarantee_id="DF-0015",
    api_endpoints=_DROP_ENDPOINTS,
    applies_to=_ROW_DEPENDENT_PROPERTIES,
    precondition=lambda context: _removes_rows(context),
    reason="Rows are removed by index label, and the index is not tracked (e.g., `df.drop(df[mask].index)`)",
)
def dataframe_drop_rows() -> None:
    """Which rows are removed, and how many, depends on the index labels and often on the data itself."""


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
    removes_rows = _removes_rows(context)
    if removes_rows:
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
    removes_rows = axis == 0
    return removes_rows


def _get_remaining_columns(context: GuaranteeCalculationContext) -> list[Any]:
    """Calculates the columns that `DataFrame.drop` keeps, raising a `KeyError` for absent labels like pandas does."""
    df_self = get_self(context)
    self_columns = context.state.property_resolver.get_property(node=df_self, property="columns")
    columns = list(self_columns)
    dropped_columns = _get_dropped_columns(context)
    absent_columns = [column for column in dropped_columns if column not in columns]
    kwargs = context.state.node_kwarg_resolver.get(context.node)
    errors = kwargs.get_const("errors")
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
