import math
import numbers
from typing import Any

import pandas

from dille.astroid_tools.kwargs.enriched_kwargs import EnrichedKwargs
from dille.guarantees.calculator import GuaranteeCalculationContext
from dille.guarantees.calculators.basics import any_column_has_missing_values, inherit_property
from dille.guarantees.calculators.sklearn_util import (
    constructor_value_is,
    get_constructor_kwargs,
    get_fitted_input,
    get_float_output_dtype,
    transformer_output_is_nd_array,
)
from dille.guarantees.decorators import multi_guarantee, multi_non_derivable_guarantee

_ENDPOINT = "sklearn.impute.SimpleImputer"
_TRANSFORM_ENDPOINTS = (f"{_ENDPOINT}.transform", f"{_ENDPOINT}.fit_transform")
_FLOAT_STRATEGIES = ("mean", "median")


@multi_guarantee(
    guarantee_id="SI-0001",
    api_endpoints=_TRANSFORM_ENDPOINTS,
    applies_to=("row_count",),
)
def simple_imputer_row_count(context: GuaranteeCalculationContext) -> Any:
    return inherit_property(context, data_parameter="X")


@multi_guarantee(
    guarantee_id="SI-0002",
    api_endpoints=_TRANSFORM_ENDPOINTS,
    applies_to=("hasna",),
    precondition=lambda context: _fill_value_is_not_missing(context),
)
def simple_imputer_has_no_missing_values(context: GuaranteeCalculationContext) -> bool:
    # Every missing entry of a retained feature is replaced by a non-missing statistic or fill value.
    return False


@multi_guarantee(
    guarantee_id="SI-0003",
    api_endpoints=_TRANSFORM_ENDPOINTS,
    applies_to=("columns", "column_count", "shape"),
    precondition=lambda context: constructor_value_is(context, parameter="add_indicator", expected=False),
)
def simple_imputer_feature_structure(context: GuaranteeCalculationContext) -> Any:
    """Features are retained one-to-one unless features that were empty during fitting are dropped."""
    if _may_drop_empty_features(context) and _has_empty_fitted_feature(context):
        # TODO: Raise `GuaranteeNotImplementedError` instead, or a `ValueError` if this case should not be supported;
        # replace the `NotImplementedError`s in the entire guarantee suite this way for consistency.
        raise NotImplementedError("SimpleImputer drops features that are empty during fitting")
    structure = inherit_property(context, data_parameter="X")
    return structure


@multi_guarantee(
    guarantee_id="SI-0004",
    api_endpoints=_TRANSFORM_ENDPOINTS,
    applies_to=("dtype",),
    precondition=lambda context: _uses_float_strategy(context),
)
def simple_imputer_dtype(context: GuaranteeCalculationContext) -> str:
    return get_float_output_dtype(context, data_parameter="X")


@multi_non_derivable_guarantee(
    guarantee_id="SI-0005",
    api_endpoints=_TRANSFORM_ENDPOINTS,
    applies_to=("pearson", "spearman", "kendall"),
    precondition=lambda context: _imputes_missing_values(context),
    reason="Imputing missing values changes how values are paired across features, which depends on the joint distribution",
)
def simple_imputer_correlation_with_missing_values() -> None:
    """Correlations are calculated against every feature, so imputing any feature affects all of them."""


def _imputes_missing_values(context: GuaranteeCalculationContext) -> bool:
    """Tests whether the transformed input contains missing values that are replaced by a non-missing value."""
    constructor_kwargs = get_constructor_kwargs(context)
    if not _argument_is_nan_or_na(kwargs=constructor_kwargs, keyword="missing_values"):
        # Other placeholders (e.g., `-1`) mark entries that the `hasna` property does not detect.
        return False
    if not _fill_value_is_not_missing(context):
        # Missing values are replaced by missing values, which leaves the value pairings unchanged.
        return False
    imputes_missing_values = any_column_has_missing_values(context, data_parameter="X")
    return imputes_missing_values


def _fill_value_is_not_missing(context: GuaranteeCalculationContext) -> bool:
    if not constructor_value_is(context, parameter="strategy", expected="constant"):
        # Learned statistics ignore missing values; empty features are dropped or filled with zero.
        return True
    kwargs = get_constructor_kwargs(context)
    is_missing = _argument_is_nan_or_na(kwargs=kwargs, keyword="fill_value")
    is_not_missing = not is_missing
    return is_not_missing


def _argument_is_nan_or_na(kwargs: EnrichedKwargs, *, keyword: str) -> bool:
    """
    Tests whether an argument is a scalar NaN or `pandas.NA`. These are the placeholders that mark the same entries
    as missing as the `hasna` property does (scikit-learn treats them alike as well). Only defaults and constant
    literals are resolved; other explicit arguments (e.g., `numpy.nan` or `-1`) raise an exception.
    """
    value = kwargs.get_const(keyword)
    is_nan = isinstance(value, numbers.Real) and math.isnan(value)
    is_nan_or_na = is_nan or value is pandas.NA
    return is_nan_or_na


def _uses_float_strategy(context: GuaranteeCalculationContext) -> bool:
    strategy = get_constructor_kwargs(context).get_const("strategy")
    uses_float_strategy = strategy in _FLOAT_STRATEGIES
    return uses_float_strategy


def _may_drop_empty_features(context: GuaranteeCalculationContext) -> bool:
    keeps_empty_features = constructor_value_is(context, parameter="keep_empty_features", expected=True)
    uses_constant_strategy = constructor_value_is(context, parameter="strategy", expected="constant")
    may_drop = not keeps_empty_features and not uses_constant_strategy
    return may_drop


def _has_empty_fitted_feature(context: GuaranteeCalculationContext) -> bool:
    fit_data = get_fitted_input(context, estimator_endpoint=_ENDPOINT, data_parameter="X")
    columns = context.state.property_resolver.get_property(node=fit_data, property="columns")
    has_empty_feature = any(
        context.state.property_resolver.get_property(node=fit_data, property="nunique", column_name=column) == 0
        for column in columns
    )
    return has_empty_feature


@multi_guarantee(
    guarantee_id="SI-0006",
    api_endpoints=_TRANSFORM_ENDPOINTS,
    applies_to=("is_nd_array",),
)
def simple_imputer_is_nd_array(context: GuaranteeCalculationContext) -> bool:
    return transformer_output_is_nd_array(context)
