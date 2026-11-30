"""
Guarantees of `sklearn.preprocessing.Normalizer`, which scales every row to unit norm. Fitting does nothing, so
`transform` and `fit_transform` behave alike.
"""

from typing import Any

from dille.guarantees.calculator import GuaranteeCalculationContext
from dille.guarantees.calculators.basics import inherit_property
from dille.guarantees.calculators.index_lineage import INDEX_PROPERTIES
from dille.guarantees.decorators import multi_guarantee, multi_non_derivable_guarantee
from dille.guarantees.definitions.sklearn.transformer_index import calculate_transformer_index_property

_ENDPOINT = "sklearn.preprocessing.Normalizer"
_TRANSFORM_ENDPOINTS = (f"{_ENDPOINT}.transform", f"{_ENDPOINT}.fit_transform")


@multi_guarantee(
    guarantee_id="NRM-0001",
    api_endpoints=_TRANSFORM_ENDPOINTS,
    applies_to=("columns", "column_count", "row_count", "shape"),
)
def normalizer_structure(context: GuaranteeCalculationContext) -> Any:
    """Every value is divided by the norm of its row, which keeps the rows and columns."""
    return inherit_property(context, data_parameter="X")


@multi_guarantee(
    guarantee_id="NRM-0002",
    api_endpoints=_TRANSFORM_ENDPOINTS,
    applies_to=("hasna",),
)
def normalizer_hasna(context: GuaranteeCalculationContext) -> bool:
    """Normalizer rejects inputs with missing values."""
    # Missing values are rejected before transforming.
    return False


@multi_non_derivable_guarantee(
    guarantee_id="NRM-0003",
    api_endpoints=_TRANSFORM_ENDPOINTS,
    applies_to=("nunique", "spearman"),
    reason="Each row is divided by its own norm, which depends on all features of that row",
)
def normalizer_row_scaled_statistics() -> None:
    """The divisor differs per row, so equal values of a feature may become different, and different values equal."""


@multi_guarantee(
    guarantee_id="NRM-0004",
    api_endpoints=_TRANSFORM_ENDPOINTS,
    applies_to=INDEX_PROPERTIES,
)
def normalizer_index(context: GuaranteeCalculationContext) -> Any:
    """The index of the output follows from the configured output container (see `calculate_transformer_index_property`)."""
    index_property = calculate_transformer_index_property(context)
    return index_property
