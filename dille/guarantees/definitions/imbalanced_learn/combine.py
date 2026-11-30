"""
Guarantees of the combined samplers of imbalanced-learn, which over-sample with SMOTE and then clean the result:
`SMOTEENN` (edited nearest neighbours) and `SMOTETomek` (Tomek links). Like SMOTE, they return the container type and
labels of their inputs and reject missing values; the values of `X` are synthetic, and the cleaning step removes a
data-dependent number of rows, so the class counts are not derivable. Their results must be unpacked into `X` and `y`.
"""

from typing import Any

from dille.guarantees.calculator import GuaranteeCalculationContext
from dille.guarantees.calculators.basics import inherit_property
from dille.guarantees.calculators.index_lineage import INDEX_PROPERTIES
from dille.guarantees.calculators.shadow_properties.annotations import COLUMN_STATISTIC_TAG, CORRELATION_TAG
from dille.guarantees.calculators.shadow_properties.registry import load_shadow_properties
from dille.guarantees.decorators import guarantee, multi_guarantee, multi_non_derivable_guarantee, non_derivable_guarantee
from dille.guarantees.definitions.imbalanced_learn.util import calculate_resampled_index_property, inherit_from_sampler_input

_SMOTEENN = "imblearn.combine.SMOTEENN.fit_resample"
_INPUT_PARAMETERS = ("X", "y")
_SHADOW_PROPERTIES = load_shadow_properties()
_CORRELATION_PROPERTIES = tuple(name for name, prop in _SHADOW_PROPERTIES.items() if CORRELATION_TAG in prop.tags)
# Statistics of the resampled values. `hasna` is guaranteed separately; `is_parseable_to_numeric` is not resampled
# away, as SMOTE only accepts numeric features.
_RESAMPLED_STATISTICS = tuple(
    name
    for name, prop in _SHADOW_PROPERTIES.items()
    if COLUMN_STATISTIC_TAG in prop.tags and name not in ("hasna", "is_parseable_to_numeric")
)


@guarantee(
    guarantee_id="SMEN-0001",
    api_endpoint=_SMOTEENN,
    applies_to=("columns", "column_count", "dtype", "is_nd_array"),
)
def smoteenn_inherited_structure(context: GuaranteeCalculationContext) -> Any:
    """imbalanced-learn returns the container type of its inputs, with the same labels and dtypes."""
    if context.output_idx is None or context.output_idx not in range(len(_INPUT_PARAMETERS)):
        raise ValueError("SMOTEENN.fit_resample results must be unpacked into X and y")
    input_parameter = _INPUT_PARAMETERS[context.output_idx]
    prop = inherit_property(context, data_parameter=input_parameter)
    return prop


@guarantee(
    guarantee_id="SMEN-0002",
    api_endpoint=_SMOTEENN,
    applies_to=("hasna",),
)
def smoteenn_hasna(context: GuaranteeCalculationContext) -> bool:
    """SMOTE and ENN reject inputs with missing values, so the resampled data never contains them."""
    return False


@non_derivable_guarantee(
    guarantee_id="SMEN-0003",
    api_endpoint=_SMOTEENN,
    applies_to=("row_count", "shape", *_RESAMPLED_STATISTICS, *_CORRELATION_PROPERTIES, "vif"),
    reason=(
        "SMOTE interpolates synthetic samples at random positions, and ENN removes samples based on the labels of their "
        "nearest neighbours; both depend on the geometry of the feature space"
    ),
)
def smoteenn_resampled_values() -> None:
    """Unlike plain SMOTE, whose class counts follow from `sampling_strategy`, ENN removes an unknown number of rows."""


_SMOTE_TOMEK_ENDPOINTS = tuple(f"imblearn.combine.SMOTETomek.{method}" for method in ("fit_resample", "fit_sample"))


@multi_guarantee(
    guarantee_id="SMT-0001",
    api_endpoints=_SMOTE_TOMEK_ENDPOINTS,
    applies_to=("columns", "column_count"),
)
def smote_tomek_inherited_structure(context: GuaranteeCalculationContext) -> Any:
    """imbalanced-learn returns the container type of its inputs, with the same labels."""
    return inherit_from_sampler_input(context)


@multi_guarantee(
    guarantee_id="SMT-0002",
    api_endpoints=_SMOTE_TOMEK_ENDPOINTS,
    applies_to=("hasna",),
)
def smote_tomek_hasna(context: GuaranteeCalculationContext) -> bool:
    """SMOTE and Tomek links reject missing values in `X` and `y`."""
    # Missing values are rejected before resampling.
    return False


@multi_non_derivable_guarantee(
    guarantee_id="SMT-0003",
    api_endpoints=_SMOTE_TOMEK_ENDPOINTS,
    applies_to=("row_count", "shape", "nunique", "value_counts", "spearman"),
    reason="SMOTE interpolates synthetic samples between neighbouring samples, and Tomek links then remove an unknown "
    "number of samples based on their nearest neighbours; both depend on the geometry of the feature space",
)
def smote_tomek_resampled_values() -> None:
    """The values of `X` are synthetic, and the class counts of `y` depend on how many samples form Tomek links."""


@guarantee(
    guarantee_id="SMEN-0004",
    api_endpoint=_SMOTEENN,
    applies_to=INDEX_PROPERTIES,
)
def smoteenn_index(context: GuaranteeCalculationContext) -> Any:
    """`SMOTEENN` returns pandas outputs with a new default index (see `calculate_resampled_index_property`)."""
    index_property = calculate_resampled_index_property(context)
    return index_property


@multi_guarantee(
    guarantee_id="SMT-0004",
    api_endpoints=_SMOTE_TOMEK_ENDPOINTS,
    applies_to=INDEX_PROPERTIES,
)
def smote_tomek_index(context: GuaranteeCalculationContext) -> Any:
    """`SMOTETomek` returns pandas outputs with a new default index (see `calculate_resampled_index_property`)."""
    index_property = calculate_resampled_index_property(context)
    return index_property
