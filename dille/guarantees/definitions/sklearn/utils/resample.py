"""Guarantees of `sklearn.utils.resample`, which samples rows with replacement (by default) or without."""

from typing import Any

from dille.guarantees.calculator import GuaranteeCalculationContext
from dille.guarantees.decorators import guarantee, non_derivable_guarantee
from dille.guarantees.definitions.sklearn.utils.util import (
    PROPAGATED_PROPERTIES,
    ROW_STRUCTURE_PROPERTIES,
    calculate_sampled_row_structure,
    has_static_sample_count,
    inherit_sampled_input,
)

_ENDPOINT = "sklearn.utils.resample"


@guarantee(
    guarantee_id="RES-0001",
    api_endpoint=_ENDPOINT,
    applies_to=PROPAGATED_PROPERTIES,
)
def resample_propagated_properties(context: GuaranteeCalculationContext) -> Any:
    """
    Design decision (sampling): the columns and their statistics are inherited from the corresponding input as if
    nothing was sampled, although sampling with replacement duplicates and omits rows at runtime. `column_count` follows
    from the input's `column_count`, and `nunique` can exceed `row_count`.
    """
    return inherit_sampled_input(context)


@guarantee(
    guarantee_id="RES-0002",
    api_endpoint=_ENDPOINT,
    applies_to=ROW_STRUCTURE_PROPERTIES,
    precondition=lambda context: has_static_sample_count(context),
)
def resample_row_structure(context: GuaranteeCalculationContext) -> Any:
    """
    Design decision (sampling): the structure follows from the input's `row_count` and the explicit `n_samples` (by
    default, as many rows as the input), never from the propagated statistics.
    """
    kwargs = context.state.node_kwarg_resolver.get(context.node)
    replaces = kwargs.get_const(keyword="replace") is not False
    structure = calculate_sampled_row_structure(context, allows_more_rows=replaces)
    return structure


@non_derivable_guarantee(
    guarantee_id="RES-0003",
    api_endpoint=_ENDPOINT,
    applies_to=ROW_STRUCTURE_PROPERTIES,
    precondition=lambda context: not has_static_sample_count(context),
    reason="The number of samples is computed at runtime",
)
def resample_row_structure_with_dynamic_count() -> None:
    """Design decision (sampling): the structure is only derived from statically resolvable arguments."""
