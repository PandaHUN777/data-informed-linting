"""
Guarantees of the imbalanced-learn under-samplers `RandomUnderSampler`, `NearMiss`, and `TomekLinks`. Their results
must be unpacked into `X` and `y`; `output_idx` tells which one is requested. The legacy `fit_sample` (removed in
imbalanced-learn 0.8) is registered as an alias of `fit_resample`.

Design decision (sampling): removing rows changes the statistics of `X` at runtime, but they are propagated as if
nothing was sampled. Any feature's problem (e.g., missing data or a strong correlation) may persist in the subsample,
so the classifier remains at risk. This does not apply to `y`, whose `value_counts` follow the resampling, or rules
would report an imbalance that the sampler removed. Consequently, `nunique` may exceed `row_count`.
"""

from typing import Any

from dille.guarantees.calculator import GuaranteeCalculationContext
from dille.guarantees.calculators.index_lineage import INDEX_PROPERTIES
from dille.guarantees.calculators.index_lineage_helpers import subset_index_property
from dille.guarantees.calculators.sklearn_util import get_constructor_kwargs
from dille.guarantees.decorators import multi_guarantee, multi_non_derivable_guarantee
from dille.guarantees.definitions.imbalanced_learn.util import (
    calculate_resampled_index_property,
    get_resampled_class_counts,
    get_sampler_input,
    inherit_from_sampler_input,
    is_labels_output,
)

_MODULE = "imblearn.under_sampling"
_RESAMPLE_METHODS = ("fit_resample", "fit_sample")
_RANDOM_UNDER_SAMPLER_ENDPOINTS = tuple(f"{_MODULE}.RandomUnderSampler.{method}" for method in _RESAMPLE_METHODS)
_NEAR_MISS_ENDPOINTS = tuple(f"{_MODULE}.NearMiss.{method}" for method in _RESAMPLE_METHODS)
_TOMEK_LINKS_ENDPOINTS = tuple(f"{_MODULE}.TomekLinks.{method}" for method in _RESAMPLE_METHODS)
_ALL_ENDPOINTS = (*_RANDOM_UNDER_SAMPLER_ENDPOINTS, *_NEAR_MISS_ENDPOINTS, *_TOMEK_LINKS_ENDPOINTS)
_NA_REJECTING_ENDPOINTS = (*_NEAR_MISS_ENDPOINTS, *_TOMEK_LINKS_ENDPOINTS)
_RESAMPLED_LABEL_PROPERTIES = ("value_counts", "nunique")
# NearMiss-3 only selects among the nearest neighbours of the minority samples, which may be fewer than requested.
_INEXACT_NEAR_MISS_VERSION = 3


@multi_guarantee(
    guarantee_id="US-0001",
    api_endpoints=_ALL_ENDPOINTS,
    applies_to=("columns", "column_count"),
)
def under_sampler_inherited_structure(context: GuaranteeCalculationContext) -> Any:
    """
    Under-samplers keep the container type and the labels of their inputs. Design decision (sampling): the full set of
    columns is propagated, and `column_count` follows from the input's `column_count`.
    """
    return inherit_from_sampler_input(context)


@multi_guarantee(
    guarantee_id="US-0002",
    api_endpoints=_ALL_ENDPOINTS,
    applies_to=("nunique", "value_counts", "spearman"),
    precondition=lambda context: not is_labels_output(context),
)
def under_sampler_feature_statistics(context: GuaranteeCalculationContext) -> Any:
    """
    Design decision (sampling): the statistics of `X` are inherited as if no row was removed, although they change at
    runtime (e.g., `nunique` may exceed the resampled `row_count`).
    """
    return inherit_from_sampler_input(context)


@multi_guarantee(
    guarantee_id="US-0003",
    api_endpoints=_RANDOM_UNDER_SAMPLER_ENDPOINTS,
    applies_to=("hasna",),
)
def random_under_sampler_hasna(context: GuaranteeCalculationContext) -> bool:
    """
    RandomUnderSampler accepts missing values in `X`, but rejects missing labels. Design decision (sampling): a
    subsample may contain the missing values of its input, so `hasna` of `X` is inherited.
    """
    if is_labels_output(context):
        # Missing labels are rejected before resampling.
        return False
    hasna = inherit_from_sampler_input(context)
    return hasna


@multi_guarantee(
    guarantee_id="US-0004",
    api_endpoints=_NA_REJECTING_ENDPOINTS,
    applies_to=("hasna",),
)
def nearest_neighbour_under_sampler_hasna(context: GuaranteeCalculationContext) -> bool:
    """NearMiss and TomekLinks reject missing values in `X` and `y`."""
    # Missing values are rejected before resampling.
    return False


@multi_guarantee(
    guarantee_id="US-0005",
    api_endpoints=(*_RANDOM_UNDER_SAMPLER_ENDPOINTS, *_NEAR_MISS_ENDPOINTS),
    applies_to=("row_count", "shape"),
    precondition=lambda context: _selects_requested_counts(context),
)
def under_sampler_row_count(context: GuaranteeCalculationContext) -> Any:
    """
    The rows follow from the class counts of `y` and `sampling_strategy`, which lowers the targeted classes to the size
    of the minority class. Design decision (sampling): the structure is only derived from the input's structure and the
    explicit arguments, never from the propagated `columns`.
    """
    class_counts = get_resampled_class_counts(context, sampling_type="under-sampling")
    row_count = sum(class_counts.values())
    if context.property_name == "row_count":
        return row_count
    input_shape = inherit_from_sampler_input(context)
    shape = (row_count, *input_shape[1:])
    return shape


@multi_guarantee(
    guarantee_id="US-0006",
    api_endpoints=(*_RANDOM_UNDER_SAMPLER_ENDPOINTS, *_NEAR_MISS_ENDPOINTS),
    applies_to=_RESAMPLED_LABEL_PROPERTIES,
    precondition=lambda context: is_labels_output(context) and _selects_requested_counts(context),
)
def under_sampler_label_counts(context: GuaranteeCalculationContext) -> Any:
    """The class counts of `y` follow from `sampling_strategy`, so that rules see the balance the sampler created."""
    value_counts = get_resampled_class_counts(context, sampling_type="under-sampling")
    if context.property_name == "value_counts":
        return value_counts
    nunique = len([count for count in value_counts.values() if count > 0])
    return nunique


@multi_non_derivable_guarantee(
    guarantee_id="US-0007",
    api_endpoints=(*_TOMEK_LINKS_ENDPOINTS, *_NEAR_MISS_ENDPOINTS),
    applies_to=("row_count", "shape"),
    precondition=lambda context: not _selects_requested_counts(context),
    reason="TomekLinks removes the samples that form Tomek links, and NearMiss-3 selects among the nearest neighbours of "
    "the minority samples; how many samples remain depends on the geometry of the feature space",
)
def under_sampler_row_count_from_neighbours() -> None:
    """The number of removed samples is not determined by `sampling_strategy`."""


@multi_non_derivable_guarantee(
    guarantee_id="US-0008",
    api_endpoints=(*_TOMEK_LINKS_ENDPOINTS, *_NEAR_MISS_ENDPOINTS),
    applies_to=_RESAMPLED_LABEL_PROPERTIES,
    precondition=lambda context: is_labels_output(context) and not _selects_requested_counts(context),
    reason="TomekLinks removes the samples that form Tomek links, and NearMiss-3 selects among the nearest neighbours of "
    "the minority samples; how many samples of each class remain depends on the geometry of the feature space",
)
def under_sampler_label_counts_from_neighbours() -> None:
    """The class counts of `y` are the row counts of each class, which are not derivable."""


@multi_guarantee(
    guarantee_id="US-0009",
    api_endpoints=_RANDOM_UNDER_SAMPLER_ENDPOINTS,
    applies_to=INDEX_PROPERTIES,
)
def random_under_sampler_index(context: GuaranteeCalculationContext) -> Any:
    """
    `RandomUnderSampler` keeps a subset of the rows of `X` and `y`, with their index entries (arrays for array inputs).
    `index_lineage` is structural, like `row_count`, so it follows the index at runtime, not the sampling design decision.
    """
    data = get_sampler_input(context)
    index_property = subset_index_property(context, data=data)
    return index_property


@multi_guarantee(
    guarantee_id="US-0010",
    api_endpoints=(*_NEAR_MISS_ENDPOINTS, *_TOMEK_LINKS_ENDPOINTS),
    applies_to=INDEX_PROPERTIES,
)
def reindexing_under_sampler_index(context: GuaranteeCalculationContext) -> Any:
    """
    `NearMiss` and `TomekLinks` only remove rows, but return pandas outputs with a new default index (see
    `calculate_resampled_index_property`).
    """
    index_property = calculate_resampled_index_property(context)
    return index_property


def _selects_requested_counts(context: GuaranteeCalculationContext) -> bool:
    """
    Tests whether the sampler keeps exactly the number of samples that `sampling_strategy` requests: RandomUnderSampler
    and NearMiss-1/2 do, while TomekLinks and NearMiss-3 may keep more.
    """
    endpoint = context.state.call_name_resolver.resolve(context.node)
    if endpoint in _TOMEK_LINKS_ENDPOINTS:
        # Tomek links ignore the requested counts.
        return False
    if endpoint in _RANDOM_UNDER_SAMPLER_ENDPOINTS:
        # Random sampling always selects the requested counts.
        return True
    constructor_kwargs = get_constructor_kwargs(context)
    version = constructor_kwargs.get_const(keyword="version")
    selects_requested_counts = version != _INEXACT_NEAR_MISS_VERSION
    return selects_requested_counts
