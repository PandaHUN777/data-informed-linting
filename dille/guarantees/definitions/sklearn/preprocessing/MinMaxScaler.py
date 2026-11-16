from numbers import Number

import astroid.nodes as nodes
import numpy

from dille.guarantees.calculator import GuaranteeCalculationContext
from dille.guarantees.calculators.basics import inherit_property
from dille.guarantees.calculators.sklearn_util import transformer_output_is_nd_array
from dille.guarantees.calculators.util import get_target_from_previous_or_self
from dille.guarantees.decorators import guarantee, multi_guarantee

_ENDPOINT = "sklearn.preprocessing.MinMaxScaler"
_TRANSFORM_ENDPOINTS = (f"{_ENDPOINT}.transform", f"{_ENDPOINT}.fit_transform")


@multi_guarantee(
    guarantee_id="MMS-0002",
    api_endpoints=_TRANSFORM_ENDPOINTS,
    applies_to=("dtype",),
)
def minmax_scaler_dtype(context: GuaranteeCalculationContext) -> str:
    return "float64"


@multi_guarantee(
    guarantee_id="MMS-0003",
    api_endpoints=_TRANSFORM_ENDPOINTS,
    applies_to=("columns", "column_count", "shape", "nunique", "hasna"),
)
def minmax_scaler_inherited_structure(context: GuaranteeCalculationContext):
    return inherit_property(context, data_parameter="X")


@guarantee(
    guarantee_id="MMS-0004",
    api_endpoint=f"{_ENDPOINT}.transform",
    applies_to=("mean", "min", "max", "std", "variance"),
)
def minmax_scaler_transform_point_statistic(context: GuaranteeCalculationContext) -> float:
    return _point_is_minmax_transform(context, target="X", previous_target="X", from_previous=_TRANSFORM_PREVIOUS)


@guarantee(
    guarantee_id="MMS-0005",
    api_endpoint=f"{_ENDPOINT}.transform",
    applies_to=("l2_norm",),
)
def minmax_scaler_transform_l2_norm(context: GuaranteeCalculationContext) -> Number:
    return _l2_minmax_transform(context, target="X", previous_target="X", from_previous=_TRANSFORM_PREVIOUS)


@guarantee(
    guarantee_id="MMS-0006",
    api_endpoint=f"{_ENDPOINT}.fit_transform",
    applies_to=("mean", "min", "max", "std", "variance"),
)
def minmax_scaler_fit_transform_point_statistic(context: GuaranteeCalculationContext) -> float:
    return _point_is_minmax_transform(context, target="X")


@guarantee(
    guarantee_id="MMS-0007",
    api_endpoint=f"{_ENDPOINT}.fit_transform",
    applies_to=("l2_norm",),
)
def minmax_scaler_fit_transform_l2_norm(context: GuaranteeCalculationContext) -> Number:
    return _l2_minmax_transform(context, target="X")


def _feature_range(context: GuaranteeCalculationContext) -> tuple[int, int]:
    if not isinstance(context.node, nodes.Call):
        return 0, 1
    constructor = context.state.call_tracer.get_constructor_of(context.node)
    if not isinstance(constructor, nodes.Call):
        return 0, 1
    kwargs = context.state.node_kwarg_resolver.get(constructor)
    return kwargs.get_const("feature_range")


_TRANSFORM_PREVIOUS = (f"{_ENDPOINT}.fit", f"{_ENDPOINT}.fit_transform")


def _point_is_minmax_transform(
    context: GuaranteeCalculationContext,
    *,
    target: str,
    previous_target: str | None = None,
    from_previous: tuple[str, ...] | None = None,
) -> float:
    fit_data = get_target_from_previous_or_self(
        context, target=target, previous_target=previous_target, from_previous=from_previous
    )
    kwargs = context.state.node_kwarg_resolver.get(context.node)
    transformed = kwargs.get(target)
    if not isinstance(fit_data, nodes.NodeNG) or not isinstance(transformed, nodes.NodeNG):
        raise TypeError("MinMaxScaler inputs must resolve to AST nodes")
    fit_min = context.state.property_resolver.get_property(node=fit_data, property="min", column_name=context.target_column)
    fit_max = context.state.property_resolver.get_property(node=fit_data, property="max", column_name=context.target_column)
    delta = fit_max - fit_min
    if delta != 0:
        transformed_value = context.state.property_resolver.get_property(
            node=transformed, property=context.property_name, column_name=context.target_column
        )
        scaled = (transformed_value - fit_min) / delta
    else:
        scaled = 0.0
    minimum, maximum = _feature_range(context)
    scaled_point = minimum + scaled * (maximum - minimum)
    return scaled_point


def _l2_minmax_transform(
    context: GuaranteeCalculationContext,
    *,
    target: str,
    previous_target: str | None = None,
    from_previous: tuple[str, ...] | None = None,
) -> Number:
    fit_data = get_target_from_previous_or_self(
        context, target=target, previous_target=previous_target, from_previous=from_previous
    )
    kwargs = context.state.node_kwarg_resolver.get(context.node)
    transformed = kwargs.get(target)
    if not isinstance(fit_data, nodes.NodeNG) or not isinstance(transformed, nodes.NodeNG):
        raise TypeError("MinMaxScaler inputs must resolve to AST nodes")
    fit_min = context.state.property_resolver.get_property(node=fit_data, property="min", column_name=context.target_column)
    fit_max = context.state.property_resolver.get_property(node=fit_data, property="max", column_name=context.target_column)
    l2_norm = context.state.property_resolver.get_property(
        node=transformed, property="l2_norm", column_name=context.target_column
    )
    row_count = context.state.property_resolver.get_property(
        node=transformed, property="row_count", column_name=context.target_column
    )
    data_sum = context.state.property_resolver.get_property(node=transformed, property="sum", column_name=context.target_column)
    range_min, range_max = _feature_range(context)
    fit_range = fit_max - fit_min
    if fit_range == 0:
        return abs(range_min) * numpy.sqrt(row_count)
    alpha = (range_max - range_min) / fit_range
    beta = range_min - alpha * fit_min
    sum_squares = alpha**2 * l2_norm**2 + 2 * alpha * beta * data_sum + row_count * beta**2
    return numpy.sqrt(sum_squares)


@multi_guarantee(
    guarantee_id="MMS-0008",
    api_endpoints=_TRANSFORM_ENDPOINTS,
    applies_to=("is_nd_array",),
)
def minmax_scaler_is_nd_array(context: GuaranteeCalculationContext) -> bool:
    return transformer_output_is_nd_array(context)
