"""
Guarantees of the `index_lineage` and `index_name` of imbalanced-learn samplers. `index_lineage` is structural, like
`row_count`, so it follows the index at runtime, not the sampling design decision. In imbalanced-learn 0.14,
`RandomUnderSampler` selects rows of pandas inputs with their index entries, whereas every other sampler returns pandas outputs
with a new default index, also when it only removes rows (e.g., `NearMiss`) or changes nothing (`FunctionSampler`).
"""

from typing import Any

from dille.guarantees.calculator import GuaranteeCalculationContext
from dille.guarantees.calculators.index_lineage import (
    INDEX_NAME,
    INDEX_PROPERTIES,
    NoIndex,
    TrackedIndex,
    Unknown,
    get_fresh_range,
    resolve_index_lineage,
    subset_index_property,
)
from dille.guarantees.decorators import multi_guarantee
from dille.guarantees.definitions.imbalanced_learn.util import get_sampler_input

_RESAMPLE_METHODS = ("fit_resample", "fit_sample")
_RANDOM_UNDER_SAMPLER_ENDPOINTS = tuple(f"imblearn.under_sampling.RandomUnderSampler.{method}" for method in _RESAMPLE_METHODS)
_REINDEXING_SAMPLERS = (
    "imblearn.under_sampling.NearMiss",
    "imblearn.under_sampling.TomekLinks",
    "imblearn.over_sampling.RandomOverSampler",
    "imblearn.over_sampling.SMOTE",
    "imblearn.over_sampling.ADASYN",
    "imblearn.over_sampling.BorderlineSMOTE",
    "imblearn.over_sampling.SVMSMOTE",
    "imblearn.over_sampling.SMOTENC",
    "imblearn.combine.SMOTETomek",
    "imblearn.FunctionSampler",
)
_REINDEXING_SAMPLER_ENDPOINTS = (
    *(f"{sampler}.{method}" for sampler in _REINDEXING_SAMPLERS for method in _RESAMPLE_METHODS),
    # imbalanced-learn added SMOTEENN after renaming `fit_sample`.
    "imblearn.combine.SMOTEENN.fit_resample",
)


@multi_guarantee(
    guarantee_id="IL-0027",
    api_endpoints=_RANDOM_UNDER_SAMPLER_ENDPOINTS,
    applies_to=INDEX_PROPERTIES,
)
def random_under_sampler_index(context: GuaranteeCalculationContext) -> Any:
    """`RandomUnderSampler` keeps a subset of the rows of `X` and `y`, with their index entries (arrays for array inputs)."""
    data = get_sampler_input(context)
    index_property = subset_index_property(context, data=data)
    return index_property


@multi_guarantee(
    guarantee_id="IL-0028",
    api_endpoints=_REINDEXING_SAMPLER_ENDPOINTS,
    applies_to=INDEX_PROPERTIES,
)
def reindexing_sampler_index(context: GuaranteeCalculationContext) -> Any:
    """
    These samplers return `X` and `y` with a new default index (one entry per resampled row) for pandas inputs, and
    arrays for array inputs. The index of an input that is not known to be either is unknown.
    """
    data = get_sampler_input(context)
    input_lineage = resolve_index_lineage(context, node=data)
    if isinstance(input_lineage, NoIndex) and context.property_name == INDEX_NAME:
        raise ValueError("An array has no index")
    if context.property_name == INDEX_NAME:
        # A default index has no name.
        return None
    if isinstance(input_lineage, NoIndex):
        return input_lineage
    if not isinstance(input_lineage, TrackedIndex):
        # An input with an untracked index may also be an array.
        lineage = Unknown()
        return lineage
    lineage = get_fresh_range(context)
    return lineage
