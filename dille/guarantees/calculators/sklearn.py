"""Shared transfer helpers for fitted scikit-learn transformers."""

from collections.abc import Sequence
from typing import Any

import astroid.nodes as nodes

from dille.astroid_tools.kwargs.enriched_kwargs import EnrichedKwargs
from dille.guarantees.calculator import GuaranteeCalculationContext
from dille.guarantees.calculators.util import get_target_from_previous_or_self

PRESERVED_FLOAT_DTYPES = ("float64", "float32", "float16")
DEFAULT_FLOAT_DTYPE = "float64"


def get_constructor_kwargs(context: GuaranteeCalculationContext) -> EnrichedKwargs:
    """Returns the arguments of the constructor of the estimator on which the current method is called."""
    if not isinstance(context.node, nodes.Call):
        raise TypeError(f"Expected nodes.Call, received {type(context.node)}")
    constructor = context.state.call_tracer.get_constructor_of(context.node)
    if not isinstance(constructor, nodes.Call):
        raise TypeError(f"Expected nodes.Call for the constructor, received {type(constructor)}")
    kwargs = context.state.node_kwarg_resolver.get(constructor)
    return kwargs


def constructor_value_is(context: GuaranteeCalculationContext, *, parameter: str, expected: Any) -> bool:
    """Tests whether a constructor argument statically resolves to the expected value."""
    kwargs = get_constructor_kwargs(context)
    value = kwargs.get_const(parameter)
    is_expected = value == expected
    return is_expected


def get_fitted_input(
    context: GuaranteeCalculationContext,
    *,
    estimator_endpoint: str,
    data_parameter: str = "X",
) -> nodes.NodeNG:
    """
    Returns the data the estimator was fitted on: the input of the current call
    for `fit_transform`, and the input of the most recent fitting call otherwise.
    """
    called_endpoint = context.state.call_name_resolver.resolve(context.node)
    from_previous: Sequence[str] | None = None
    if called_endpoint != f"{estimator_endpoint}.fit_transform":
        from_previous = (f"{estimator_endpoint}.fit", f"{estimator_endpoint}.fit_transform")
    fit_data = get_target_from_previous_or_self(
        context,
        target=data_parameter,
        previous_target=data_parameter,
        from_previous=from_previous,
    )
    if not isinstance(fit_data, nodes.NodeNG):
        raise TypeError(f"Expected nodes.NodeNG for the fitted input, received {type(fit_data)}")
    return fit_data


def get_float_output_dtype(
    context: GuaranteeCalculationContext,
    *,
    data_parameter: str = "X",
    preserved_float_dtypes: Sequence[str] = PRESERVED_FLOAT_DTYPES,
    default_float_dtype: str = DEFAULT_FLOAT_DTYPE,
) -> str:
    """
    Calculates the dtype of transformers that validate their input with sklearn's
    `FLOAT_DTYPES`: floating inputs keep their precision, other inputs become float64.
    """
    kwargs = context.state.node_kwarg_resolver.get(context.node)
    data = kwargs.get(data_parameter)
    input_dtype = context.state.property_resolver.get_property(node=data, property="dtype", column_name=context.target_column)
    output_dtype = input_dtype if input_dtype in preserved_float_dtypes else default_float_dtype
    return output_dtype
