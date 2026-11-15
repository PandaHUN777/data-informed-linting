from typing import Any

from dille.guarantees.calculator import GuaranteeCalculationContext
from dille.guarantees.calculators.basics import any_column_has_missing_values, inherit_property
from dille.guarantees.calculators.pandas import (
    calculate_hasna_property,
    dataframe_drop_columns,
    dropna_column_property,
    dropna_hasna,
    dropna_rows,
    fillna_hasna,
    fillna_moments,
)
from dille.guarantees.decorators import multi_guarantee, multi_non_derivable_guarantee

_DATAFRAME_ENDPOINTS = ("pandas.DataFrame", "pandas.core.frame.DataFrame")


@multi_guarantee(
    guarantee_id="DF-0001",
    api_endpoints=tuple(f"{api}.fillna" for api in _DATAFRAME_ENDPOINTS),
    applies_to=("hasna",),
)
def dataframe_fillna_hasna(context: GuaranteeCalculationContext) -> bool:
    return fillna_hasna(context)


@multi_guarantee(
    guarantee_id="DF-0002",
    api_endpoints=tuple(f"{api}.fillna" for api in _DATAFRAME_ENDPOINTS),
    applies_to=("columns", "column_count", "shape"),
)
def dataframe_fillna_structure(context: GuaranteeCalculationContext) -> Any:
    return inherit_property(context, data_parameter="self")


@multi_guarantee(
    guarantee_id="DF-0003",
    api_endpoints=tuple(f"{api}.fillna" for api in _DATAFRAME_ENDPOINTS),
    applies_to=("value_counts", "l2_norm", "nunique", "min", "max"),
)
def dataframe_fillna_statistics(context: GuaranteeCalculationContext) -> Any:
    return calculate_hasna_property(context)


@multi_guarantee(
    guarantee_id="DF-0004",
    api_endpoints=tuple(f"{api}.fillna" for api in _DATAFRAME_ENDPOINTS),
    applies_to=("spearman", "pearson", "kendall"),
    precondition=lambda context: not any_column_has_missing_values(context, data_parameter="self"),
)
def dataframe_fillna_correlation(context: GuaranteeCalculationContext) -> Any:
    """Without missing values, nothing is filled, so the correlations are unchanged."""
    return inherit_property(context, data_parameter="self")


@multi_non_derivable_guarantee(
    guarantee_id="DF-0013",
    api_endpoints=tuple(f"{api}.fillna" for api in _DATAFRAME_ENDPOINTS),
    applies_to=("spearman", "pearson", "kendall"),
    precondition=lambda context: any_column_has_missing_values(context, data_parameter="self"),
    reason="Filling missing values changes how values are paired across columns, which depends on the joint distribution",
)
def dataframe_fillna_correlation_with_missing_values() -> None:
    """Correlations are calculated against every column, so filling any column affects all of them."""


@multi_guarantee(
    guarantee_id="DF-0005",
    api_endpoints=tuple(f"{api}.fillna" for api in _DATAFRAME_ENDPOINTS),
    applies_to=("mean", "variance", "std"),
)
def dataframe_fillna_moments(context: GuaranteeCalculationContext) -> Any:
    return fillna_moments(context)


@multi_guarantee(
    guarantee_id="DF-0006",
    api_endpoints=tuple(f"{api}.drop" for api in _DATAFRAME_ENDPOINTS),
    applies_to=("columns",),
)
def dataframe_drop_columns_guarantee(context: GuaranteeCalculationContext) -> list[str]:
    return dataframe_drop_columns(context)


@multi_guarantee(
    guarantee_id="DF-0007",
    api_endpoints=tuple(f"{api}.copy" for api in _DATAFRAME_ENDPOINTS),
    applies_to=("*",),
)
def dataframe_copy_properties(context: GuaranteeCalculationContext) -> Any:
    return inherit_property(context, data_parameter="self")


@multi_guarantee(
    guarantee_id="DF-0008",
    api_endpoints=tuple(f"{api}.dropna" for api in _DATAFRAME_ENDPOINTS),
    applies_to=("hasna",),
)
def dataframe_dropna_hasna(context: GuaranteeCalculationContext) -> bool:
    return dropna_hasna(context)


@multi_guarantee(
    guarantee_id="DF-0009",
    api_endpoints=tuple(f"{api}.dropna" for api in _DATAFRAME_ENDPOINTS),
    applies_to=("columns", "column_count", "l2_norm", "min", "max", "spearman", "pearson", "kendall", "variance"),
)
def dataframe_dropna_inherited_properties(context: GuaranteeCalculationContext) -> Any:
    return dropna_column_property(context)


@multi_guarantee(
    guarantee_id="DF-0010",
    api_endpoints=tuple(f"{api}.dropna" for api in _DATAFRAME_ENDPOINTS),
    applies_to=("nunique",),
)
def dataframe_dropna_nunique(context: GuaranteeCalculationContext) -> Any:
    return dropna_column_property(context)


@multi_guarantee(
    guarantee_id="DF-0011",
    api_endpoints=tuple(f"{api}.dropna" for api in _DATAFRAME_ENDPOINTS),
    applies_to=("value_counts",),
)
def dataframe_dropna_value_counts(context: GuaranteeCalculationContext) -> Any:
    return dropna_column_property(context)


@multi_guarantee(
    guarantee_id="DF-0012",
    api_endpoints=tuple(f"{api}.dropna" for api in _DATAFRAME_ENDPOINTS),
    applies_to=("row_count", "shape"),
)
def dataframe_dropna_rows(context: GuaranteeCalculationContext) -> Any:
    return dropna_rows(context)
