"""
Guarantees of `sklearn.impute.IterativeImputer`, which imputes missing values by regressing every feature on the other features. Imputed values are computed from
the other features of each row, so the statistics of imputed columns are not derivable (cf. SI-0005).
"""

from typing import Any

# Dille imports the endpoint to resolve its arguments, which scikit-learn only allows once the experimental API is enabled.
from sklearn.experimental import enable_iterative_imputer  # noqa: F401

from dille.guarantees.calculator import GuaranteeCalculationContext
from dille.guarantees.calculators.index_lineage import INDEX_PROPERTIES
from dille.guarantees.calculators.sklearn_util import transformer_output_is_nd_array
from dille.guarantees.decorators import multi_guarantee, multi_non_derivable_guarantee
from dille.guarantees.definitions.sklearn.impute.util import (
    IMPUTER_STRUCTURE_PROPERTIES,
    calculate_imputer_structure,
    inherit_unimputed_property,
    input_has_missing_values,
    target_column_has_missing_values,
)
from dille.guarantees.definitions.sklearn.transformer_index import calculate_transformer_index_property

_ENDPOINT = "sklearn.impute.IterativeImputer"
_TRANSFORM_ENDPOINTS = (f"{_ENDPOINT}.fit_transform", f"{_ENDPOINT}.transform")
_REASON = "Imputed values are computed from the other features of each row, so they depend on the joint distribution"


@multi_guarantee(
    guarantee_id="IIM-0001",
    api_endpoints=_TRANSFORM_ENDPOINTS,
    applies_to=IMPUTER_STRUCTURE_PROPERTIES,
)
def iterative_imputer_structure(context: GuaranteeCalculationContext) -> Any:
    return calculate_imputer_structure(context, estimator_endpoint=_ENDPOINT)


@multi_guarantee(
    guarantee_id="IIM-0002",
    api_endpoints=_TRANSFORM_ENDPOINTS,
    applies_to=("hasna",),
)
def iterative_imputer_hasna(context: GuaranteeCalculationContext) -> bool:
    """Every missing value of a retained feature is imputed (mirrors SI-0002); empty kept features are filled with 0."""
    # Every missing entry is replaced by an imputed value.
    return False


@multi_guarantee(
    guarantee_id="IIM-0003",
    api_endpoints=_TRANSFORM_ENDPOINTS,
    applies_to=("nunique",),
    precondition=lambda context: not target_column_has_missing_values(context),
)
def iterative_imputer_complete_column_nunique(context: GuaranteeCalculationContext) -> int:
    """A column without missing values is not imputed, so its values are unchanged."""
    return inherit_unimputed_property(context)


@multi_non_derivable_guarantee(
    guarantee_id="IIM-0004",
    api_endpoints=_TRANSFORM_ENDPOINTS,
    applies_to=("nunique",),
    precondition=lambda context: target_column_has_missing_values(context),
    reason=_REASON,
)
def iterative_imputer_imputed_column_nunique() -> None:
    """The imputed values may or may not coincide with existing values."""


@multi_guarantee(
    guarantee_id="IIM-0005",
    api_endpoints=_TRANSFORM_ENDPOINTS,
    applies_to=("spearman",),
    precondition=lambda context: not input_has_missing_values(context),
)
def iterative_imputer_complete_correlation(context: GuaranteeCalculationContext) -> Any:
    """Without missing values, nothing is imputed, so the correlations are unchanged."""
    return inherit_unimputed_property(context)


@multi_non_derivable_guarantee(
    guarantee_id="IIM-0006",
    api_endpoints=_TRANSFORM_ENDPOINTS,
    applies_to=("spearman",),
    precondition=lambda context: input_has_missing_values(context),
    reason=_REASON,
)
def iterative_imputer_imputed_correlation() -> None:
    """Correlations are calculated against every feature, so imputing any feature affects all of them."""


@multi_guarantee(
    guarantee_id="IIM-0007",
    api_endpoints=_TRANSFORM_ENDPOINTS,
    applies_to=("is_nd_array",),
)
def iterative_imputer_is_nd_array(context: GuaranteeCalculationContext) -> bool:
    return transformer_output_is_nd_array(context)


@multi_guarantee(
    guarantee_id="IIM-0008",
    api_endpoints=_TRANSFORM_ENDPOINTS,
    applies_to=INDEX_PROPERTIES,
)
def iterative_imputer_index(context: GuaranteeCalculationContext) -> Any:
    """The index of the output follows from the configured output container (see `calculate_transformer_index_property`)."""
    index_property = calculate_transformer_index_property(context)
    return index_property
