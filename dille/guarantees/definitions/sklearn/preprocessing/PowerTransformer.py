"""
Guarantees of `sklearn.preprocessing.PowerTransformer`. The Yeo-Johnson and Box-Cox transforms are strictly increasing
per feature, and the optional standardization is a positive affine map, so distinct values stay distinct and keep
their ranks. Missing values are ignored while fitting and kept while transforming.
"""

from typing import Any

from dille.guarantees.calculator import GuaranteeCalculationContext
from dille.guarantees.calculators.basics import inherit_property
from dille.guarantees.calculators.index_lineage import INDEX_PROPERTIES
from dille.guarantees.decorators import multi_guarantee
from dille.guarantees.definitions.sklearn.transformer_index import calculate_transformer_index_property

_ENDPOINT = "sklearn.preprocessing.PowerTransformer"
_TRANSFORM_ENDPOINTS = (f"{_ENDPOINT}.transform", f"{_ENDPOINT}.fit_transform")


@multi_guarantee(
    guarantee_id="PT-0001",
    api_endpoints=_TRANSFORM_ENDPOINTS,
    applies_to=("columns", "column_count", "row_count", "shape", "nunique", "hasna", "spearman"),
)
def power_transformer_inherited_properties(context: GuaranteeCalculationContext) -> Any:
    """A strictly increasing map per feature keeps the structure, the missing values, the distinct values, and the ranks."""
    return inherit_property(context, data_parameter="X")


@multi_guarantee(
    guarantee_id="PT-0002",
    api_endpoints=_TRANSFORM_ENDPOINTS,
    applies_to=INDEX_PROPERTIES,
)
def power_transformer_index(context: GuaranteeCalculationContext) -> Any:
    """The index of the output follows from the configured output container (see `calculate_transformer_index_property`)."""
    index_property = calculate_transformer_index_property(context)
    return index_property
