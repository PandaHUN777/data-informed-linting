"""
Guarantees of `imblearn.FunctionSampler`, which resamples with an arbitrary function. Its results must be unpacked into
`X` and `y`; `output_idx` tells which one is requested.

NOTE: Only the default `func=None` is derived, which returns the inputs unchanged. Arbitrary functions are not analyzed,
so every property is non-derivable when `func` is given, which is the common case. The derived guarantees therefore
rarely apply in practice.

Design decision (sampling): `FunctionSampler` is listed among the samplers whose statistics of `X` are propagated as
if nothing was sampled. Without `func`, nothing is sampled, so this holds exactly.
"""

from typing import Any

from dille.astroid_tools.kwargs.util import is_given
from dille.guarantees.calculator import GuaranteeCalculationContext
from dille.guarantees.calculators.index_lineage import INDEX_PROPERTIES
from dille.guarantees.calculators.sklearn_util import constructor_value_is, get_constructor_kwargs
from dille.guarantees.decorators import multi_guarantee, multi_non_derivable_guarantee
from dille.guarantees.definitions.imbalanced_learn.util import calculate_resampled_index_property, inherit_from_sampler_input

_ENDPOINTS = tuple(f"imblearn.FunctionSampler.{method}" for method in ("fit_resample", "fit_sample"))
_PROPERTIES = ("columns", "column_count", "row_count", "shape", "nunique", "value_counts", "spearman", "hasna")


@multi_guarantee(
    guarantee_id="FS-0001",
    api_endpoints=_ENDPOINTS,
    applies_to=tuple(prop for prop in _PROPERTIES if prop != "hasna"),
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
    """With `validate=True` (the default), the inputs are validated, which rejects missing values."""
    validates = constructor_value_is(context, parameter="validate", expected=True)
    if validates:
        # Validation calls scikit-learn's `check_X_y` without allowing non-finite values, which raises an exception for
        # missing values in `X` or `y`. Any result therefore has no missing values.
        return False
    hasna = inherit_from_sampler_input(context)
    return hasna


@multi_non_derivable_guarantee(
    guarantee_id="FS-0003",
    api_endpoints=_ENDPOINTS,
    applies_to=_PROPERTIES,
    precondition=lambda context: not _is_identity(context),
    reason="FunctionSampler applies an arbitrary function, which may return anything",
)
def function_sampler_function() -> None:
    """The function given as `func` is not analyzed."""


@multi_guarantee(
    guarantee_id="FS-0004",
    api_endpoints=_ENDPOINTS,
    applies_to=INDEX_PROPERTIES,
)
def function_sampler_index(context: GuaranteeCalculationContext) -> Any:
    """
    `FunctionSampler` returns pandas outputs with a new default index, even if the function changes nothing (see
    `calculate_resampled_index_property`).
    """
    index_property = calculate_resampled_index_property(context)
    return index_property


def _is_identity(context: GuaranteeCalculationContext) -> bool:
    constructor_kwargs = get_constructor_kwargs(context)
    has_function = is_given(constructor_kwargs, keyword="func")
    is_identity = not has_function
    return is_identity
