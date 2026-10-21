from numbers import Number

import astroid.nodes as nodes
import numpy

from dille.astroid_tools.kwargs.enriched_kwargs import build_enriched_kwargs_from_call
from dille.guarantees.calculator import GuaranteeCalculationContext
from dille.guarantees.calculators.basics import inherit_property
from dille.guarantees.calculators.util import get_target_from_previous_or_self
from dille.guarantees.decorators import guarantee, multi_guarantee

ENDPOINT = "sklearn.preprocessing.MinMaxScaler"
TRANSFORM_ENDPOINTS = (f"{ENDPOINT}.transform", f"{ENDPOINT}.fit_transform")


@multi_guarantee(
    guarantee_id="minmax-scaler-dtype",
    api_endpoints=TRANSFORM_ENDPOINTS,
    applies_to=("dtype",),
)
def minmax_scaler_dtype(context: GuaranteeCalculationContext) -> str:
    return "float64"


@multi_guarantee(
    guarantee_id="minmax-scaler-inherited-structure",
    api_endpoints=TRANSFORM_ENDPOINTS,
    applies_to=("columns", "column_count", "shape", "nunique", "hasna"),
)
def minmax_scaler_inherited_structure(context: GuaranteeCalculationContext):
    return inherit_property(context, data_parameter="X")


@guarantee(
    guarantee_id="minmax-scaler-transform-point-statistic",
    api_endpoint=f"{ENDPOINT}.transform",
    applies_to=("mean", "min", "max", "std", "var"),
)
def minmax_scaler_transform_point_statistic(context: GuaranteeCalculationContext) -> Number:
    return _point_is_minmax_transform(context, target="X", previous_target="X", from_previous=TRANSFORM_PREVIOUS)


@guarantee(
    guarantee_id="minmax-scaler-transform-l2-norm",
    api_endpoint=f"{ENDPOINT}.transform",
    applies_to=("l2_norm",),
)
def minmax_scaler_transform_l2_norm(context: GuaranteeCalculationContext) -> Number:
    return _l2_minmax_transform(context, target="X", previous_target="X", from_previous=TRANSFORM_PREVIOUS)


@guarantee(
    guarantee_id="minmax-scaler-fit-transform-point-statistic",
    api_endpoint=f"{ENDPOINT}.fit_transform",
    applies_to=("mean", "min", "max", "std", "var"),
)
def minmax_scaler_fit_transform_point_statistic(context: GuaranteeCalculationContext) -> Number:
    return _point_is_minmax_transform(context, target="X")


@guarantee(
    guarantee_id="minmax-scaler-fit-transform-l2-norm",
    api_endpoint=f"{ENDPOINT}.fit_transform",
    applies_to=("l2_norm",),
)
def minmax_scaler_fit_transform_l2_norm(context: GuaranteeCalculationContext) -> Number:
    return _l2_minmax_transform(context, target="X")


def _feature_range(context: GuaranteeCalculationContext) -> tuple[Number, Number]:
    if not isinstance(context.node, nodes.Call):
        return 0, 1
    constructor = context.state.call_tracer.get_constructor_of(context.node)
    if not isinstance(constructor, nodes.Call):
        return 0, 1
    kwargs = build_enriched_kwargs_from_call(constructor, context.state)
    return kwargs.get_const("feature_range")


TRANSFORM_PREVIOUS = (f"{ENDPOINT}.fit", f"{ENDPOINT}.fit_transform")


def _point_is_minmax_transform(
    context: GuaranteeCalculationContext,
    *,
    target: str,
    previous_target: str | None = None,
    from_previous: tuple[str, ...] | None = None,
) -> Number:
    fit_data = get_target_from_previous_or_self(
        context, target=target, previous_target=previous_target, from_previous=from_previous
    )
    transformed = context.kwargs.get(target)
    if not isinstance(fit_data, nodes.NodeNG) or not isinstance(transformed, nodes.NodeNG):
        raise TypeError("MinMaxScaler inputs must resolve to AST nodes")
    fit_min = context.state.property_resolver.get_property(node=fit_data, property="min", column_name=context.target_column)
    fit_max = context.state.property_resolver.get_property(node=fit_data, property="max", column_name=context.target_column)
    delta = fit_max - fit_min
    if delta != 0:
        transformed_value = context.state.property_resolver.get_properties(
            node=transformed, properties=context.property_name, column_name=context.target_column
        )
        scaled = (transformed_value - fit_min) / delta
    else:
        scaled = 0
    minimum, maximum = _feature_range(context)
    return minimum + scaled * (maximum - minimum)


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
    transformed = context.kwargs.get(target)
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
