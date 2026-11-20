"""
Guarantees of `imblearn.FunctionSampler`, which resamples with an arbitrary function. Only the default `func=None` is
supported, which returns its inputs unchanged; arbitrary functions are not analyzed. Its results must be unpacked into
`X` and `y`; `output_idx` tells which one is requested.

Design decision (sampling): `FunctionSampler` is listed among the samplers whose statistics of `X` are propagated as
if nothing was sampled. Without `func`, nothing is sampled, so this holds exactly.
"""

from typing import Any

from dille.astroid_tools.kwargs.util import is_given
from dille.guarantees.calculator import GuaranteeCalculationContext
from dille.guarantees.calculators.imblearn_util import inherit_from_sampler_input
from dille.guarantees.calculators.sklearn_util import constructor_value_is, get_constructor_kwargs
from dille.guarantees.decorators import multi_guarantee

_ENDPOINTS = tuple(f"imblearn.FunctionSampler.{method}" for method in ("fit_resample", "fit_sample"))


@multi_guarantee(
    guarantee_id="FS-0001",
    api_endpoints=_ENDPOINTS,
    applies_to=("columns", "column_count", "row_count", "shape", "nunique", "value_counts", "spearman"),
    precondition=lambda context: _is_identity(context),
)
def function_sampler_identity(context: GuaranteeCalculationContext) -> Any:
    """
    Without `func`, the inputs are returned unchanged, so every property is inherited, including the structure (which
    follows from the input's `row_count` and `column_count`).
    """
    return inherit_from_sampler_input(context)


@multi_guarantee(
    guarantee_id="FS-0002",
    api_endpoints=_ENDPOINTS,
    applies_to=("hasna",),
    precondition=lambda context: _is_identity(context),
)
def function_sampler_hasna(context: GuaranteeCalculationContext) -> bool:
    """With `validate=True` (the default), the inputs are validated, which rejects missing values (verified for 0.14)."""
    validates = constructor_value_is(context, parameter="validate", expected=True)
    if validates:
        # Missing values are rejected before resampling.
        return False
    hasna = inherit_from_sampler_input(context)
    return hasna


def _is_identity(context: GuaranteeCalculationContext) -> bool:
    constructor_kwargs = get_constructor_kwargs(context)
    has_function = is_given(constructor_kwargs, keyword="func")
    is_identity = not has_function
    return is_identity
