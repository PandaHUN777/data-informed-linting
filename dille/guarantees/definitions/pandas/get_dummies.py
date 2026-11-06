"""
Guarantees of `pandas.get_dummies` on DataFrames.

Columns that are not encoded are passed through unchanged; the properties of an indicator column follow from how
often its level occurs in its source column. Unsupported configurations raise `NotImplementedError`.
"""

from typing import Any

from dille.guarantees.calculator import GuaranteeCalculationContext
from dille.guarantees.calculators.pandas import get_dummies_column_property, get_dummies_correlation, get_dummies_structure
from dille.guarantees.decorators import guarantee

_ENDPOINT = "pandas.get_dummies"


def _drop_first_is_false(context: GuaranteeCalculationContext) -> bool:
    kwargs = context.state.node_kwarg_resolver.get(context.node)
    result = kwargs.get_const("drop_first") is False
    return result


def _drop_first_is_true(context: GuaranteeCalculationContext) -> bool:
    kwargs = context.state.node_kwarg_resolver.get(context.node)
    result = kwargs.get_const("drop_first") is True
    return result


@guarantee(guarantee_id="PD-0003", api_endpoint=_ENDPOINT, applies_to=("is_categorical",))
def get_dummies_is_categorical(context: GuaranteeCalculationContext) -> Any:
    return get_dummies_column_property(context)


@guarantee(guarantee_id="PD-0004", api_endpoint=_ENDPOINT, applies_to=("is_numeric",))
def get_dummies_is_numeric(context: GuaranteeCalculationContext) -> Any:
    return get_dummies_column_property(context)


@guarantee(guarantee_id="PD-0005", api_endpoint=_ENDPOINT, applies_to=("hasna",))
def get_dummies_hasna(context: GuaranteeCalculationContext) -> Any:
    return get_dummies_column_property(context)


@guarantee(guarantee_id="PD-0006", api_endpoint=_ENDPOINT, applies_to=("dtype",))
def get_dummies_dtype(context: GuaranteeCalculationContext) -> Any:
    return get_dummies_column_property(context)


@guarantee(guarantee_id="PD-0007", api_endpoint=_ENDPOINT, applies_to=("min",))
def get_dummies_min(context: GuaranteeCalculationContext) -> Any:
    return get_dummies_column_property(context)


@guarantee(guarantee_id="PD-0008", api_endpoint=_ENDPOINT, applies_to=("max",))
def get_dummies_max(context: GuaranteeCalculationContext) -> Any:
    return get_dummies_column_property(context)


@guarantee(guarantee_id="PD-0009", api_endpoint=_ENDPOINT, applies_to=("nunique",))
def get_dummies_nunique(context: GuaranteeCalculationContext) -> Any:
    return get_dummies_column_property(context)


@guarantee(guarantee_id="PD-0010", api_endpoint=_ENDPOINT, applies_to=("shape", "row_count", "column_count"))
def get_dummies_shape_guarantee(context: GuaranteeCalculationContext) -> Any:
    return get_dummies_structure(context)


@guarantee(guarantee_id="PD-0011", api_endpoint=_ENDPOINT, applies_to=("columns",))
def get_dummies_columns_guarantee(context: GuaranteeCalculationContext) -> Any:
    return get_dummies_structure(context)


@guarantee(guarantee_id="PD-0012", api_endpoint=_ENDPOINT, applies_to=("mean",))
def get_dummies_mean_guarantee(context: GuaranteeCalculationContext) -> Any:
    return get_dummies_column_property(context)


@guarantee(
    guarantee_id="PD-0013",
    api_endpoint=_ENDPOINT,
    applies_to=("spearman", "pearson", "kendall"),
    precondition=_drop_first_is_false,
)
def get_dummies_correlation_without_drop_first(context: GuaranteeCalculationContext) -> Any:
    return get_dummies_correlation(context)


@guarantee(
    guarantee_id="PD-0014",
    api_endpoint=_ENDPOINT,
    applies_to=("spearman", "pearson", "kendall"),
    precondition=_drop_first_is_true,
)
def get_dummies_correlation_with_drop_first(context: GuaranteeCalculationContext) -> Any:
    return get_dummies_correlation(context)


@guarantee(
    guarantee_id="PD-0015",
    api_endpoint=_ENDPOINT,
    applies_to=("l2_norm", "std", "variance"),
)
def get_dummies_dispersion_statistics(context: GuaranteeCalculationContext) -> Any:
    return get_dummies_column_property(context)
