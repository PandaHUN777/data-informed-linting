"""Guarantees of `sklearn.utils.shuffle`, which permutes the rows (and optionally keeps only `n_samples` of them)."""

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

_ENDPOINT = "sklearn.utils.shuffle"


@guarantee(
    guarantee_id="SHF-0001",
    api_endpoint=_ENDPOINT,
    applies_to=PROPAGATED_PROPERTIES,
)
def shuffle_propagated_properties(context: GuaranteeCalculationContext) -> Any:
    """
    A permutation of the rows changes neither the values of a column nor how they pair with other columns, so every
    property is inherited from the corresponding input. Design decision (sampling): with `n_samples`, only a subsample
    remains at runtime, but the statistics are still inherited, so `nunique` can exceed `row_count`.
    """
    return inherit_sampled_input(context)


@guarantee(
    guarantee_id="SHF-0002",
    api_endpoint=_ENDPOINT,
    applies_to=ROW_STRUCTURE_PROPERTIES,
    precondition=lambda context: has_static_sample_count(context),
)
def shuffle_row_structure(context: GuaranteeCalculationContext) -> Any:
    """
    Design decision (sampling): the structure follows from the input's `row_count` and the explicit `n_samples` (by
    default, every row), never from the propagated statistics. Shuffling never adds rows.
    """
    structure = calculate_sampled_row_structure(context, allows_more_rows=False)
    return structure


@non_derivable_guarantee(
    guarantee_id="SHF-0003",
    api_endpoint=_ENDPOINT,
    applies_to=ROW_STRUCTURE_PROPERTIES,
    precondition=lambda context: not has_static_sample_count(context),
    reason="The number of samples is computed at runtime",
)
def shuffle_row_structure_with_dynamic_count() -> None:
    """Design decision (sampling): the structure is only derived from statically resolvable arguments."""
