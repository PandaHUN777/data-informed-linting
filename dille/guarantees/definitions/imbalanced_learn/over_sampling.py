"""
Guarantees of the imbalanced-learn over-samplers. Their results must be unpacked into `X` and `y`; `output_idx` tells
which one is requested. imbalanced-learn 0.8 removed the legacy `fit_sample`, which is registered as an alias of
`fit_resample` nonetheless, as analyzed code may still use it.

Design decision (sampling): `RandomOverSampler` duplicates rows, and the statistics of `X` are propagated as if
nothing was sampled (see `random_over_sampler_feature_statistics`). This does not apply to the SMOTE-like samplers,
which create synthetic values, nor to `y`, whose `value_counts` follow the resampling.
"""

from typing import Any

from dille.astroid_tools.kwargs.util import is_given
from dille.guarantees.calculator import GuaranteeCalculationContext
from dille.guarantees.calculators.index_lineage import INDEX_PROPERTIES
from dille.guarantees.calculators.sklearn_util import get_constructor_kwargs
from dille.guarantees.decorators import multi_guarantee, multi_non_derivable_guarantee
from dille.guarantees.definitions.imbalanced_learn.util import (
    calculate_resampled_index_property,
    get_resampled_class_counts,
    inherit_from_sampler_input,
    is_labels_output,
)

_MODULE = "imblearn.over_sampling"
_RESAMPLE_METHODS = ("fit_resample", "fit_sample")
_RANDOM_OVER_SAMPLER_ENDPOINTS = tuple(f"{_MODULE}.RandomOverSampler.{method}" for method in _RESAMPLE_METHODS)
# The SMOTE-like samplers that generate exactly the samples that `sampling_strategy` requests.
_EXACT_SMOTE_ENDPOINTS = tuple(
    f"{_MODULE}.{sampler}.{method}" for sampler in ("SMOTE", "SMOTENC") for method in _RESAMPLE_METHODS
)
# The SMOTE-like samplers whose number of synthetic samples depends on the geometry of the feature space.
_APPROXIMATE_SMOTE_ENDPOINTS = tuple(
    f"{_MODULE}.{sampler}.{method}" for sampler in ("ADASYN", "BorderlineSMOTE", "SVMSMOTE") for method in _RESAMPLE_METHODS
)
_SMOTE_ENDPOINTS = (*_EXACT_SMOTE_ENDPOINTS, *_APPROXIMATE_SMOTE_ENDPOINTS)
# The SMOTE-like samplers that reject missing values in every feature (SMOTENC accepts them in categorical features).
_NA_REJECTING_SMOTE_ENDPOINTS = tuple(
    endpoint for endpoint in _SMOTE_ENDPOINTS if not endpoint.startswith(f"{_MODULE}.SMOTENC.")
)
_SMOTENC_ENDPOINTS = tuple(f"{_MODULE}.SMOTENC.{method}" for method in _RESAMPLE_METHODS)
_SYNTHETIC_FEATURE_STATISTICS = ("nunique", "value_counts", "spearman")


@multi_guarantee(
    guarantee_id="ROS-0001",
    api_endpoints=_RANDOM_OVER_SAMPLER_ENDPOINTS,
    applies_to=("columns", "column_count", "dtype", "hasna"),
)
def random_over_sampler_inherited_properties(context: GuaranteeCalculationContext) -> Any:
    """
    Resampled rows are copies of input rows, so the schema and missingness are unchanged. Design decision (sampling):
    the full set of columns is propagated; `columns` and `column_count` both follow from the input.
    """
    return inherit_from_sampler_input(context)


@multi_guarantee(
    guarantee_id="ROS-0002",
    api_endpoints=_RANDOM_OVER_SAMPLER_ENDPOINTS,
    applies_to=("row_count", "shape"),
)
def random_over_sampler_row_count(context: GuaranteeCalculationContext) -> Any:
    """
    The rows follow from the class counts of `y` and `sampling_strategy`, and the other dimensions from the input.
    Design decision (sampling): unlike the statistics of `X`, which are propagated as if nothing was sampled, the
    structure is only derived from the input's structure and the explicit arguments, so `nunique` may exceed
    `row_count`.
    """
    class_counts = get_resampled_class_counts(context, sampling_type="over-sampling")
    row_count = sum(class_counts.values())
    if context.property_name == "row_count":
        return row_count
    input_shape = inherit_from_sampler_input(context)
    shape = (row_count, *input_shape[1:])
    return shape


@multi_guarantee(
    guarantee_id="ROS-0003",
    api_endpoints=_RANDOM_OVER_SAMPLER_ENDPOINTS,
    applies_to=("nunique", "unique", "min", "max"),
    precondition=lambda context: is_labels_output(context) or not _has_shrinkage(context),
)
def random_over_sampler_value_support(context: GuaranteeCalculationContext) -> Any:
    """
    Without shrinkage, rows are duplicated and every class is retained, so the set of values is unchanged. Shrinkage
    only perturbs `X`, so the classes of `y` are retained either way.
    """
    return inherit_from_sampler_input(context)


@multi_guarantee(
    guarantee_id="ROS-0004",
    api_endpoints=_RANDOM_OVER_SAMPLER_ENDPOINTS,
    applies_to=("value_counts",),
    precondition=lambda context: is_labels_output(context),
)
def random_over_sampler_label_counts(context: GuaranteeCalculationContext) -> dict[Any, int]:
    """The class counts of `y` follow from `sampling_strategy`, so that rules see the balance the sampler created."""
    value_counts = get_resampled_class_counts(context, sampling_type="over-sampling")
    return value_counts


@multi_guarantee(
    guarantee_id="ROS-0005",
    api_endpoints=_RANDOM_OVER_SAMPLER_ENDPOINTS,
    applies_to=("value_counts", "spearman"),
    precondition=lambda context: not (is_labels_output(context) or _has_shrinkage(context)),
)
def random_over_sampler_feature_statistics(context: GuaranteeCalculationContext) -> Any:
    """
    Design decision (sampling): the statistics of `X` are propagated as if nothing was sampled, although duplicating
    rows changes the counts and correlations at runtime. Any feature's problem (e.g., a strong correlation) persists in
    the resampled data, so the classifier remains at risk.
    """
    return inherit_from_sampler_input(context)


@multi_non_derivable_guarantee(
    guarantee_id="ROS-0006",
    api_endpoints=_RANDOM_OVER_SAMPLER_ENDPOINTS,
    applies_to=("nunique", "unique", "min", "max", "value_counts", "spearman"),
    precondition=lambda context: not is_labels_output(context) and _has_shrinkage(context),
    reason="With shrinkage, RandomOverSampler perturbs the duplicated samples with random noise (a smoothed bootstrap)",
)
def random_over_sampler_smoothed_bootstrap() -> None:
    """The perturbed values are synthetic, like those of SMOTE."""


@multi_guarantee(
    guarantee_id="SMO-0001",
    api_endpoints=_SMOTE_ENDPOINTS,
    applies_to=("columns", "column_count"),
)
def smote_inherited_structure(context: GuaranteeCalculationContext) -> Any:
    """SMOTE-like samplers return the container type of their inputs, with the same labels."""
    return inherit_from_sampler_input(context)


@multi_guarantee(
    guarantee_id="SMO-0002",
    api_endpoints=_NA_REJECTING_SMOTE_ENDPOINTS,
    applies_to=("hasna",),
)
def smote_hasna(context: GuaranteeCalculationContext) -> bool:
    """These samplers reject missing values in `X` and `y`."""
    # Missing values are rejected before resampling.
    return False


@multi_guarantee(
    guarantee_id="SMO-0003",
    api_endpoints=_SMOTENC_ENDPOINTS,
    applies_to=("hasna",),
)
def smotenc_hasna(context: GuaranteeCalculationContext) -> bool:
    """
    SMOTENC rejects missing values in `y` and in continuous features, but treats a missing categorical value as a
    category of its own. The original samples are kept, so the missing values of
    `X` are retained, and a synthetic sample takes the most frequent category of its neighbours, which may be missing.
    Without missing values, none can be created.
    """
    if is_labels_output(context):
        # Missing labels are rejected before resampling.
        return False
    hasna = inherit_from_sampler_input(context)
    return hasna


@multi_guarantee(
    guarantee_id="SMO-0004",
    api_endpoints=_EXACT_SMOTE_ENDPOINTS,
    applies_to=("row_count", "shape"),
)
def smote_row_count(context: GuaranteeCalculationContext) -> Any:
    """
    SMOTE and SMOTENC generate exactly the number of samples that `sampling_strategy` requests for every class, and
    keep the original samples.
    """
    class_counts = get_resampled_class_counts(context, sampling_type="over-sampling")
    row_count = sum(class_counts.values())
    if context.property_name == "row_count":
        return row_count
    input_shape = inherit_from_sampler_input(context)
    shape = (row_count, *input_shape[1:])
    return shape


@multi_guarantee(
    guarantee_id="SMO-0005",
    api_endpoints=_EXACT_SMOTE_ENDPOINTS,
    applies_to=("value_counts",),
    precondition=lambda context: is_labels_output(context),
)
def smote_label_counts(context: GuaranteeCalculationContext) -> dict[Any, int]:
    """The class counts of `y` follow from `sampling_strategy`, so that rules see the balance the sampler created."""
    value_counts = get_resampled_class_counts(context, sampling_type="over-sampling")
    return value_counts


@multi_guarantee(
    guarantee_id="SMO-0006",
    api_endpoints=_SMOTE_ENDPOINTS,
    applies_to=("nunique",),
    precondition=lambda context: is_labels_output(context),
)
def smote_label_nunique(context: GuaranteeCalculationContext) -> int:
    """Over-samplers keep every sample and only add samples of existing classes, so the classes are unchanged."""
    return inherit_from_sampler_input(context)


@multi_non_derivable_guarantee(
    guarantee_id="SMO-0007",
    api_endpoints=_SMOTE_ENDPOINTS,
    applies_to=_SYNTHETIC_FEATURE_STATISTICS,
    precondition=lambda context: not is_labels_output(context),
    reason="Synthetic values are interpolated between neighbouring samples, so the new values and their correlations "
    "depend on the joint distribution",
)
def smote_synthetic_feature_statistics() -> None:
    """The design decision on sampling does not apply to SMOTE-like samplers, as their values are synthetic."""


@multi_non_derivable_guarantee(
    guarantee_id="SMO-0008",
    api_endpoints=_APPROXIMATE_SMOTE_ENDPOINTS,
    applies_to=("row_count", "shape"),
    reason="ADASYN, BorderlineSMOTE, and SVMSMOTE decide how many samples to generate per class from the geometry of the "
    "feature space (e.g., the number of samples in danger), so the class counts differ from sampling_strategy",
)
def approximate_smote_row_count() -> None:
    """ADASYN distributes the samples by density, and the borderline variants skip classes without samples in danger."""


@multi_non_derivable_guarantee(
    guarantee_id="SMO-0009",
    api_endpoints=_APPROXIMATE_SMOTE_ENDPOINTS,
    applies_to=("value_counts",),
    precondition=lambda context: is_labels_output(context),
    reason="ADASYN, BorderlineSMOTE, and SVMSMOTE decide how many samples to generate per class from the geometry of the "
    "feature space (e.g., the number of samples in danger), so the class counts differ from sampling_strategy",
)
def approximate_smote_label_counts() -> None:
    """The class counts of `y` are the row counts of each class, which are not derivable."""


@multi_guarantee(
    guarantee_id="ROS-0007",
    api_endpoints=_RANDOM_OVER_SAMPLER_ENDPOINTS,
    applies_to=INDEX_PROPERTIES,
)
def random_over_sampler_index(context: GuaranteeCalculationContext) -> Any:
    """`RandomOverSampler` returns pandas outputs with a new default index (see `calculate_resampled_index_property`)."""
    index_property = calculate_resampled_index_property(context)
    return index_property


@multi_guarantee(
    guarantee_id="SMO-0010",
    api_endpoints=_SMOTE_ENDPOINTS,
    applies_to=INDEX_PROPERTIES,
)
def smote_index(context: GuaranteeCalculationContext) -> Any:
    """SMOTE-like samplers return pandas outputs with a new default index (see `calculate_resampled_index_property`)."""
    index_property = calculate_resampled_index_property(context)
    return index_property


def _has_shrinkage(context: GuaranteeCalculationContext) -> bool:
    """
    Tests whether `shrinkage` is given. By default (`shrinkage=None`), RandomOverSampler duplicates randomly chosen rows.
    With shrinkage, it draws a smoothed bootstrap instead: every duplicated row is perturbed with Gaussian noise, whose
    scale is `shrinkage` times a bandwidth that follows from the standard deviation of each feature.
    """
    constructor_kwargs = get_constructor_kwargs(context)
    has_shrinkage = is_given(constructor_kwargs, keyword="shrinkage")
    return has_shrinkage
