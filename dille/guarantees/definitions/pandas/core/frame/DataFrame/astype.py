"""
Guarantees of `DataFrame.astype`, which casts every column (or the columns of a dict) to a dtype. Rows and columns are
unchanged. A cast maps every value on its own, so the value statistics follow from casting the `value_counts` keys:
float-to-int truncation merges values, and `astype(str)` turns missing values into the string `"nan"`.
"""

from typing import Any

from pandas.api.types import is_bool_dtype, is_numeric_dtype

from dille.astroid_tools.static_values import resolve_static_dtype
from dille.guarantees.calculator import GuaranteeCalculationContext
from dille.guarantees.calculators.basics import inherit_property
from dille.guarantees.calculators.index_lineage import INDEX_PROPERTIES
from dille.guarantees.calculators.index_lineage_helpers import inherit_index_property
from dille.guarantees.calculators.value_mapping import MAPPED_VALUE_PROPERTIES, SeriesOperationResult, apply_series_operation
from dille.guarantees.decorators import multi_guarantee
from dille.guarantees.definitions.pandas.core.frame.DataFrame.util import get_method_endpoints, get_self
from dille.guarantees.guarantee_not_implemented_error import GuaranteeNotImplementedError
from dille.guarantees.non_derivable_guarantee import GuaranteeNotDerivableError

_ASTYPE_ENDPOINTS = get_method_endpoints(method="astype")
# Marks columns that a dict `dtype` does not cast.
_UNCHANGED = object()


@multi_guarantee(
    guarantee_id="DF-0036",
    api_endpoints=_ASTYPE_ENDPOINTS,
    applies_to=("columns", "column_count", "row_count", "shape"),
)
def dataframe_astype_structure(context: GuaranteeCalculationContext) -> Any:
    """Casting keeps every row and column."""
    return inherit_property(context, data_parameter="self")


@multi_guarantee(
    guarantee_id="DF-0037",
    api_endpoints=_ASTYPE_ENDPOINTS,
    applies_to=(*MAPPED_VALUE_PROPERTIES, "dtype"),
)
def dataframe_astype_value_statistics(context: GuaranteeCalculationContext) -> Any:
    """Casts the distinct values of the target column like pandas does, and re-aggregates those that coincide."""
    dtype = _get_column_dtype(context, column=context.target_column)
    if dtype is _UNCHANGED:
        prop = inherit_property(context, data_parameter="self")
        return prop
    result = _cast_column(context, column=context.target_column, dtype=dtype)
    if context.property_name == "dtype":
        dtype_name = result.dtype
        return dtype_name
    prop = result.mapped.get_property(context.property_name)
    return prop


@multi_guarantee(
    guarantee_id="DF-0038",
    api_endpoints=_ASTYPE_ENDPOINTS,
    applies_to=("spearman",),
)
def dataframe_astype_correlation(context: GuaranteeCalculationContext) -> Any:
    """
    Correlations are calculated against every column, so they are inherited only if the cast preserves the order of
    the values of every column. Numeric casts that merge values (e.g., truncating floats) change the ranks of the
    affected rows, which depends on the joint distribution. Casts to other kinds of values are not supported.
    """
    df_self = get_self(context)
    self_columns = context.state.property_resolver.get_property(node=df_self, property="columns")
    for column in self_columns:
        dtype = _get_column_dtype(context, column=column)
        if dtype is _UNCHANGED:
            continue
        _require_order_preserving_cast(context, column=column, dtype=dtype)
    prop = inherit_property(context, data_parameter="self")
    return prop


@multi_guarantee(
    guarantee_id="DF-0078",
    api_endpoints=_ASTYPE_ENDPOINTS,
    applies_to=INDEX_PROPERTIES,
)
def dataframe_astype_index(context: GuaranteeCalculationContext) -> Any:
    """Casting columns to other dtypes keeps every row with its index entry."""
    index_property = inherit_index_property(context, data=get_self(context))
    return index_property


def _get_column_dtype(context: GuaranteeCalculationContext, *, column: Any) -> Any:
    kwargs = context.state.node_kwarg_resolver.get(context.node)
    dtype = resolve_static_dtype(context.state.data_tracer, node=kwargs.get_node(keyword="dtype"))
    if not isinstance(dtype, dict):
        return dtype
    column_dtype = dtype.get(column, _UNCHANGED)
    return column_dtype


def _require_order_preserving_cast(context: GuaranteeCalculationContext, *, column: Any, dtype: Any) -> None:
    df_self = get_self(context)
    source_dtype = context.state.property_resolver.get_property(node=df_self, property="dtype", column_name=column)
    result = _cast_column(context, column=column, dtype=dtype)
    is_numeric_cast = all(is_numeric_dtype(item) and not is_bool_dtype(item) for item in (str(source_dtype), result.dtype))
    if not is_numeric_cast:
        raise GuaranteeNotImplementedError(
            f"astype correlations are only supported for numeric casts, received {source_dtype} to {result.dtype}"
        )
    present_pairs = sorted((value, mapped) for value, mapped in result.pairs if value == value)
    mapped_values = [mapped for _, mapped in present_pairs]
    preserves_missing_values = all(mapped != mapped for value, mapped in result.pairs if value != value)
    is_strictly_increasing = all(left < right for left, right in zip(mapped_values, mapped_values[1:]))
    if not is_strictly_increasing or not preserves_missing_values:
        raise GuaranteeNotDerivableError(
            context,
            reason=f"Casting column {column!r} to {result.dtype} merges values, which changes the ranks of the affected "
            "rows depending on how they pair with other columns",
        )


def _cast_column(context: GuaranteeCalculationContext, *, column: Any, dtype: Any) -> SeriesOperationResult:
    kwargs = context.state.node_kwarg_resolver.get(context.node)
    errors = kwargs.get_const(keyword="errors")
    df_self = get_self(context)
    result = apply_series_operation(
        context, node=df_self, column=column, operation=lambda series: series.astype(dtype, errors=errors)
    )
    return result
