from numbers import Number
from typing import Any

from dille.guarantees.calculator import GuaranteeCalculationContext
from dille.guarantees.calculators.basics import inherit_property
from dille.guarantees.calculators.index_lineage import INDEX_PROPERTIES
from dille.guarantees.calculators.sklearn_util import get_fitted_input, get_float_output_dtype, transformer_output_is_nd_array
from dille.guarantees.decorators import multi_guarantee
from dille.guarantees.definitions.sklearn.transformer_index import calculate_transformer_index_property

_ENDPOINT = "sklearn.preprocessing.MaxAbsScaler"
_TRANSFORM_ENDPOINTS = (f"{_ENDPOINT}.transform", f"{_ENDPOINT}.fit_transform")

# Statistics `s` for which scaling the data by `1 / M` yields `s / M`.
_LINEARLY_SCALED_PROPERTIES = ("mean", "median", "q25", "q75", "std", "sum", "min", "max", "l2_norm")
# Statistics `s` for which scaling the data by `1 / M` yields `s / M**2`.
_QUADRATICALLY_SCALED_PROPERTIES = ("variance",)


@multi_guarantee(
    guarantee_id="MAS-0001",
    api_endpoints=_TRANSFORM_ENDPOINTS,
    applies_to=("columns", "column_count", "shape", "row_count", "hasna", "nunique"),
)
def max_abs_scaler_inherited_structure(context: GuaranteeCalculationContext) -> Any:
    return inherit_property(context, data_parameter="X")


@multi_guarantee(
    guarantee_id="MAS-0002",
    api_endpoints=_TRANSFORM_ENDPOINTS,
    applies_to=("pearson", "spearman", "kendall", "skew", "kurtosis", "max_z_score", "max_mad_score"),
)
def max_abs_scaler_positive_scale_invariants(context: GuaranteeCalculationContext) -> Any:
    """Every feature is multiplied by a positive constant, which leaves these statistics unchanged."""
    return inherit_property(context, data_parameter="X")


@multi_guarantee(
    guarantee_id="MAS-0003",
    api_endpoints=_TRANSFORM_ENDPOINTS,
    applies_to=("dtype",),
)
def max_abs_scaler_dtype(context: GuaranteeCalculationContext) -> str:
    return get_float_output_dtype(context, data_parameter="X")


@multi_guarantee(
    guarantee_id="MAS-0004",
    api_endpoints=_TRANSFORM_ENDPOINTS,
    applies_to=(*_LINEARLY_SCALED_PROPERTIES, *_QUADRATICALLY_SCALED_PROPERTIES),
)
def max_abs_scaler_scaled_statistics(context: GuaranteeCalculationContext) -> Number:
    """`z = x / M`, where `M` is the largest absolute value of the feature in the fitted data."""
    max_abs = _fitted_max_abs(context)
    transform_value = inherit_property(context, data_parameter="X")
    exponent = 2 if context.property_name in _QUADRATICALLY_SCALED_PROPERTIES else 1
    scaled_value = transform_value / max_abs**exponent
    return scaled_value


def _fitted_max_abs(context: GuaranteeCalculationContext) -> float:
    fit_data = get_fitted_input(context, estimator_endpoint=_ENDPOINT, data_parameter="X")
    fit_min, fit_max = context.state.property_resolver.get_properties(
        node=fit_data, properties=["min", "max"], column_name=context.target_column
    )
    max_abs = max(abs(fit_min), abs(fit_max))
    # sklearn replaces a zero scale by one, leaving all-zero features unchanged.
    scale = max_abs if max_abs != 0 else 1.0
    return scale


@multi_guarantee(
    guarantee_id="MAS-0005",
    api_endpoints=_TRANSFORM_ENDPOINTS,
    applies_to=("is_nd_array",),
)
def max_abs_scaler_is_nd_array(context: GuaranteeCalculationContext) -> bool:
    return transformer_output_is_nd_array(context)


@multi_guarantee(
    guarantee_id="MAS-0006",
    api_endpoints=_TRANSFORM_ENDPOINTS,
    applies_to=INDEX_PROPERTIES,
)
def max_abs_scaler_index(context: GuaranteeCalculationContext) -> Any:
    """The index of the output follows from the configured output container (see `calculate_transformer_index_property`)."""
    index_property = calculate_transformer_index_property(context)
    return index_property
