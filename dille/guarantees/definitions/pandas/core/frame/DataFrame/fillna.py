"""Guarantees of `DataFrame.fillna` with a scalar fill value."""

import math
from numbers import Number
from typing import Any

import astroid.nodes as nodes
import pandas
from pandas.api.types import is_numeric_dtype, is_scalar, pandas_dtype

from dille.guarantees.calculator import GuaranteeCalculationContext
from dille.guarantees.calculators.basics import any_column_has_missing_values, inherit_property
from dille.guarantees.calculators.index_lineage import INDEX_PROPERTIES
from dille.guarantees.calculators.index_lineage_helpers import inherit_index_property
from dille.guarantees.calculators.value_mapping import apply_series_operation
from dille.guarantees.decorators import multi_guarantee, multi_non_derivable_guarantee
from dille.guarantees.definitions.pandas.core.frame.DataFrame.util import get_method_endpoints, get_self
from dille.guarantees.guarantee_not_implemented_error import GuaranteeNotImplementedError
from dille.guarantees.util import get_value_counts_dict

_FILLNA_ENDPOINTS = get_method_endpoints(method="fillna")


@multi_guarantee(
    guarantee_id="DF-0001",
    api_endpoints=_FILLNA_ENDPOINTS,
    applies_to=("hasna",),
)
def dataframe_fillna_hasna(context: GuaranteeCalculationContext) -> bool:
    """Missing values are only guaranteed to be removed when all of them are filled with a non-missing scalar."""
    df_self = _get_self(context)
    hasna = context.state.property_resolver.get_property(node=df_self, property="hasna", column_name=context.target_column)
    if not hasna:
        # Filling missing values cannot introduce missing values.
        return False
    # This raises an exception when we don't know, thus silencing a potential violation.
    _ = _get_scalar_fill_value(context, require_numeric=False)
    # Every missing value is replaced by the validated, non-missing fill value.
    return False


@multi_guarantee(
    guarantee_id="DF-0002",
    api_endpoints=_FILLNA_ENDPOINTS,
    applies_to=("columns", "column_count", "shape", "row_count"),
)
def dataframe_fillna_structure(context: GuaranteeCalculationContext) -> Any:
    return inherit_property(context, data_parameter="self")


@multi_guarantee(
    guarantee_id="DF-0003",
    api_endpoints=_FILLNA_ENDPOINTS,
    applies_to=("value_counts", "l2_norm", "nunique", "min", "max"),
)
def dataframe_fillna_statistics(context: GuaranteeCalculationContext) -> Any:
    """
    Calculates `nunique`, `value_counts`, `l2_norm`, `min`, or `max` after filling the missing values of the target
    column with a scalar. These input properties exclude missing values, so the filled entries are added to them.
    """
    df_self = _get_self(context)
    hasna = context.state.property_resolver.get_property(node=df_self, property="hasna", column_name=context.target_column)
    if not hasna:
        prop = inherit_property(context, data_parameter="self")
        return prop
    match context.property_name:
        case "nunique":
            prop = _fillna_nunique(context, df_self=df_self)
        case "value_counts":
            prop = _fillna_value_counts(context, df_self=df_self)
        case "l2_norm":
            prop = _fillna_l2_norm(context, df_self=df_self)
        case "min" | "max":
            prop = _fillna_extremum(context, df_self=df_self)
        case _:
            raise ValueError(f"The fillna statistics guarantee does not apply to property {context.property_name!r}")
    return prop


@multi_guarantee(
    guarantee_id="DF-0004",
    api_endpoints=_FILLNA_ENDPOINTS,
    applies_to=("spearman", "pearson", "kendall"),
    precondition=lambda context: not any_column_has_missing_values(context, data_parameter="self"),
)
def dataframe_fillna_correlation(context: GuaranteeCalculationContext) -> Any:
    """Without missing values, nothing is filled, so the correlations are unchanged."""
    return inherit_property(context, data_parameter="self")


@multi_non_derivable_guarantee(
    guarantee_id="DF-0013",
    api_endpoints=_FILLNA_ENDPOINTS,
    applies_to=("spearman", "pearson", "kendall"),
    precondition=lambda context: any_column_has_missing_values(context, data_parameter="self"),
    reason="Filling missing values changes how values are paired across columns, which depends on the joint distribution",
)
def dataframe_fillna_correlation_with_missing_values() -> None:
    """Correlations are calculated against every column, so filling any column affects all of them."""


@multi_guarantee(
    guarantee_id="DF-0005",
    api_endpoints=_FILLNA_ENDPOINTS,
    applies_to=("mean", "variance", "std"),
)
def dataframe_fillna_moments(context: GuaranteeCalculationContext) -> float:
    """
    Calculates the `mean`, `variance`, or `std` after filling `m` missing entries
    with the scalar `c`, by pooling the `n` non-missing entries with `m` copies of `c`.
    """
    df_self = _get_self(context)
    hasna = context.state.property_resolver.get_property(node=df_self, property="hasna", column_name=context.target_column)
    if not hasna:
        prop = inherit_property(context, data_parameter="self")
        return prop
    fill_value = _get_scalar_fill_value(context, require_numeric=True)
    _require_numeric_column(context, node=df_self, column=context.target_column)
    value_counts, shape, mean, variance = context.state.property_resolver.get_properties(
        node=df_self,
        properties=["value_counts", "shape", "mean", "variance"],
        column_name=context.target_column,
    )
    total = shape[0]
    non_missing = sum(value_counts.values())
    missing = total - non_missing

    # Empty or single-value groups have no (defined) mean or variance, but contribute nothing to the pooled sums.
    mean_sum = non_missing * mean if non_missing > 0 else 0.0
    new_mean = (mean_sum + missing * fill_value) / total
    if context.property_name == "mean":
        return new_mean

    if total < 2:
        # pandas uses `ddof=1`, which leaves the variance of a single value undefined.
        return math.nan

    within_squared_deviations = (non_missing - 1) * variance if non_missing > 1 else 0.0
    squared_deviations = within_squared_deviations + missing * (fill_value - new_mean) ** 2
    if non_missing > 0:
        squared_deviations += non_missing * (mean - new_mean) ** 2
    new_variance = squared_deviations / (total - 1)
    if context.property_name == "variance":
        return new_variance
    new_std = math.sqrt(new_variance)
    return new_std


@multi_guarantee(
    guarantee_id="DF-0067",
    api_endpoints=_FILLNA_ENDPOINTS,
    applies_to=("dtype",),
)
def dataframe_fillna_dtype(context: GuaranteeCalculationContext) -> str:
    """
    Combines the dtype of the column with the type of the fill value, as pandas does (e.g., a float column filled with a
    string becomes `object`). A column without missing values keeps its dtype, as nothing is filled.
    """
    df_self = _get_self(context)
    hasna = context.state.property_resolver.get_property(node=df_self, property="hasna", column_name=context.target_column)
    if not hasna:
        dtype = inherit_property(context, data_parameter="self")
        return dtype
    fill_value = _get_scalar_fill_value(context, require_numeric=False)
    result = apply_series_operation(
        context, node=df_self, column=context.target_column, operation=lambda series: series.fillna(fill_value)
    )
    dtype_name = result.dtype
    return dtype_name


@multi_guarantee(
    guarantee_id="DF-0087",
    api_endpoints=_FILLNA_ENDPOINTS,
    applies_to=INDEX_PROPERTIES,
)
def dataframe_fillna_index(context: GuaranteeCalculationContext) -> Any:
    """Filling missing values keeps every row with its index entry."""
    index_property = inherit_index_property(context, data=get_self(context))
    return index_property


def _get_self(context: GuaranteeCalculationContext) -> nodes.NodeNG:
    """
    Returns the `self` parameter from the current `fillna` call.
    Raises a type error if it's not a `NodeNG` object.
    """
    kwargs = context.state.node_kwarg_resolver.get(context.node)
    df_self = kwargs.get_node(keyword="self", node_type=nodes.NodeNG)
    return df_self


def _fillna_nunique(context: GuaranteeCalculationContext, *, df_self: nodes.NodeNG) -> int:
    """The fill value adds one distinct value, unless the column already contains it."""
    fill_value = _get_scalar_fill_value(context, require_numeric=False)
    nunique = context.state.property_resolver.get_property(node=df_self, property="nunique", column_name=context.target_column)
    value_counts = get_value_counts_dict(context, node=df_self, column=context.target_column)
    filled_nunique = nunique if fill_value in value_counts else nunique + 1
    return filled_nunique


def _fillna_value_counts(context: GuaranteeCalculationContext, *, df_self: nodes.NodeNG) -> dict[Any, int]:
    """Every missing value becomes the fill value, so the missing count is added to the fill value's count."""
    fill_value = _get_scalar_fill_value(context, require_numeric=False)
    value_counts = get_value_counts_dict(context, node=df_self, column=context.target_column)
    missing_count = _get_missing_count(context, node=df_self, column=context.target_column)
    value_counts[fill_value] = value_counts.get(fill_value, 0) + missing_count
    # Keeps the descending-count order of `Series.value_counts`; `sorted` is stable, so ties keep their order.
    sorted_value_counts = sorted(value_counts.items(), key=lambda item: item[1], reverse=True)
    filled_value_counts = dict(sorted_value_counts)
    return filled_value_counts


def _fillna_l2_norm(context: GuaranteeCalculationContext, *, df_self: nodes.NodeNG) -> float:
    fill_value = _get_scalar_fill_value(context, require_numeric=True)
    _require_numeric_column(context, node=df_self, column=context.target_column)
    l2_norm = context.state.property_resolver.get_property(node=df_self, property="l2_norm", column_name=context.target_column)
    missing_count = _get_missing_count(context, node=df_self, column=context.target_column)
    new_l2_norm = math.sqrt(l2_norm**2 + missing_count * fill_value**2)
    return new_l2_norm


def _fillna_extremum(context: GuaranteeCalculationContext, *, df_self: nodes.NodeNG) -> Number:
    fill_value = _get_scalar_fill_value(context, require_numeric=True)
    _require_numeric_column(context, node=df_self, column=context.target_column)
    extremum = context.state.property_resolver.get_property(
        node=df_self, property=context.property_name, column_name=context.target_column
    )
    if pandas.isna(extremum):
        # Every value is missing, so every value becomes the fill value.
        new_extremum = fill_value
        return new_extremum
    select_extremum = min if context.property_name == "min" else max
    new_extremum = select_extremum(fill_value, extremum)
    return new_extremum


def _get_scalar_fill_value(context: GuaranteeCalculationContext, *, require_numeric: bool) -> Any:
    """Returns the scalar that replaces every missing value, or raises when the fill is not statically known."""
    kwargs = context.state.node_kwarg_resolver.get(context.node)
    has_default_limit = kwargs.is_default_kwarg(keyword="limit")
    if not has_default_limit:
        limit = kwargs.get_const(keyword="limit")
        if limit is not None:
            raise GuaranteeNotImplementedError("fillna with a limit fills an unknown subset of the missing values")
    # NOTE: This currently raises an exception when the specified fill value is, e.g., `float("nan")` or `numpy.nan`,
    # meaning we miss these edge cases (then again, at that point the coder _really_ wants the missing data to be missing).
    fill_value = kwargs.get_const(keyword="value")
    is_missing_value = fill_value is None or not is_scalar(fill_value) or pandas.isna(fill_value)
    if is_missing_value:
        raise GuaranteeNotImplementedError(
            f"fillna guarantees require a non-missing scalar fill value, received {fill_value!r}"
        )
    is_number = isinstance(fill_value, Number) and not isinstance(fill_value, bool)
    if require_numeric and not is_number:
        raise GuaranteeNotImplementedError(f"fillna statistics require a numeric fill value, received {fill_value!r}")
    return fill_value


def _require_numeric_column(context: GuaranteeCalculationContext, *, node: nodes.NodeNG, column: str | None) -> None:
    """Numeric properties of non-numeric columns are calculated on label-encoded values, which a fill changes."""
    dtype = context.state.property_resolver.get_property(node=node, property="dtype", column_name=column)
    pandas_column_dtype = pandas_dtype(dtype)
    is_numeric = is_numeric_dtype(pandas_column_dtype)
    if not is_numeric:
        raise GuaranteeNotImplementedError(f"Expected a numeric column, received dtype {dtype}")


def _get_missing_count(context: GuaranteeCalculationContext, *, node: nodes.NodeNG, column: str | None) -> int:
    """`value_counts` excludes missing values, so the rows it does not count are missing."""
    row_count, value_counts = context.state.property_resolver.get_properties(
        node=node, properties=["row_count", "value_counts"], column_name=column
    )
    missing_count = row_count - sum(value_counts.values())
    return missing_count
