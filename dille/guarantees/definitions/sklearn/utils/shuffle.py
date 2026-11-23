"""Guarantees of `sklearn.utils.shuffle`, which permutes the rows (and optionally keeps only `n_samples` of them)."""

from typing import Any

from dille.guarantees.calculator import GuaranteeCalculationContext
from dille.guarantees.calculators.index_lineage import INDEX_PROPERTIES
from dille.guarantees.calculators.index_lineage_helpers import inherit_index_property, subset_index_property
from dille.guarantees.decorators import guarantee
from dille.guarantees.definitions.sklearn.utils.util import (
    PROPAGATED_PROPERTIES,
    ROW_STRUCTURE_PROPERTIES,
    calculate_sampled_row_structure,
    get_sampled_input,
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
)
def shuffle_row_structure(context: GuaranteeCalculationContext) -> Any:
    """
    Design decision (sampling): the structure follows from the input's `row_count` and the explicit `n_samples` (by
    default, every row), never from the propagated statistics. Shuffling never adds rows.
    """
    structure = calculate_sampled_row_structure(context, allows_more_rows=False)
    return structure


@guarantee(
    guarantee_id="SHF-0003",
    api_endpoint=_ENDPOINT,
    applies_to=INDEX_PROPERTIES,
)
def shuffle_index(context: GuaranteeCalculationContext) -> Any:
    """Shuffling permutes the rows of every input, which keeps their index; `n_samples` keeps a subset of them."""
    kwargs = context.state.node_kwarg_resolver.get(context.node)
    data = get_sampled_input(context)
    if kwargs.get_const(keyword="n_samples") is not None:
        index_property = subset_index_property(context, data=data)
        return index_property
    index_property = inherit_index_property(context, data=data)
    return index_property
