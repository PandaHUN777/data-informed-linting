from typing import Any

from dille.guarantees.calculator import GuaranteeCalculationContext
from dille.guarantees.calculators.basics import inherit_property
from dille.guarantees.calculators.pandas import (
    calculate_hasna_property,
    dataframe_drop_columns,
    dropna_nunique,
    dropna_rows,
    dropna_value_counts,
    fillna_correlation,
    fillna_variance,
)
from dille.guarantees.decorators import multi_guarantee

DATAFRAME_ENDPOINTS = ("pandas.DataFrame", "pandas.core.frame.DataFrame")


@multi_guarantee(
    guarantee_id="dataframe-fillna-hasna",
    api_endpoints=tuple(f"{api}.fillna" for api in DATAFRAME_ENDPOINTS),
    applies_to=("hasna",),
)
def dataframe_fillna_hasna(context: GuaranteeCalculationContext) -> bool:
    return False


@multi_guarantee(
    guarantee_id="dataframe-fillna-structure",
    api_endpoints=tuple(f"{api}.fillna" for api in DATAFRAME_ENDPOINTS),
    applies_to=("columns", "column_count", "shape"),
)
def dataframe_fillna_structure(context: GuaranteeCalculationContext) -> Any:
    return inherit_property(context, data_parameter="self")


@multi_guarantee(
    guarantee_id="dataframe-fillna-statistics",
    api_endpoints=tuple(f"{api}.fillna" for api in DATAFRAME_ENDPOINTS),
    applies_to=("value_counts", "l2_norm", "nunique", "min", "max"),
)
def dataframe_fillna_statistics(context: GuaranteeCalculationContext) -> Any:
    return calculate_hasna_property(context)


@multi_guarantee(
    guarantee_id="dataframe-fillna-correlation",
    api_endpoints=tuple(f"{api}.fillna" for api in DATAFRAME_ENDPOINTS),
    applies_to=("spearman", "pearson", "kendall"),
)
def dataframe_fillna_correlation(context: GuaranteeCalculationContext) -> Any:
    return fillna_correlation(context)


@multi_guarantee(
    guarantee_id="dataframe-fillna-variance",
    api_endpoints=tuple(f"{api}.fillna" for api in DATAFRAME_ENDPOINTS),
    applies_to=("variance",),
)
def dataframe_fillna_variance(context: GuaranteeCalculationContext) -> Any:
    return fillna_variance(context)


@multi_guarantee(
    guarantee_id="dataframe-drop-columns",
    api_endpoints=tuple(f"{api}.drop" for api in DATAFRAME_ENDPOINTS),
    applies_to=("columns",),
)
def dataframe_drop_columns_guarantee(context: GuaranteeCalculationContext) -> list[str]:
    return dataframe_drop_columns(context)


@multi_guarantee(
    guarantee_id="dataframe-copy-properties",
    api_endpoints=tuple(f"{api}.copy" for api in DATAFRAME_ENDPOINTS),
    applies_to=("*",),
)
def dataframe_copy_properties(context: GuaranteeCalculationContext) -> Any:
    return inherit_property(context, data_parameter="self")


@multi_guarantee(
    guarantee_id="dataframe-dropna-hasna",
    api_endpoints=tuple(f"{api}.dropna" for api in DATAFRAME_ENDPOINTS),
    applies_to=("hasna",),
)
def dataframe_dropna_hasna(context: GuaranteeCalculationContext) -> bool:
    return False


@multi_guarantee(
    guarantee_id="dataframe-dropna-inherited-properties",
    api_endpoints=tuple(f"{api}.dropna" for api in DATAFRAME_ENDPOINTS),
    applies_to=("columns", "column_count", "l2_norm", "min", "max", "spearman", "pearson", "kendall", "variance"),
)
def dataframe_dropna_inherited_properties(context: GuaranteeCalculationContext) -> Any:
    return inherit_property(context, data_parameter="self")


@multi_guarantee(
    guarantee_id="dataframe-dropna-nunique",
    api_endpoints=tuple(f"{api}.dropna" for api in DATAFRAME_ENDPOINTS),
    applies_to=("nunique",),
)
def dataframe_dropna_nunique(context: GuaranteeCalculationContext) -> Any:
    return dropna_nunique(context)


@multi_guarantee(
    guarantee_id="dataframe-dropna-value-counts",
    api_endpoints=tuple(f"{api}.dropna" for api in DATAFRAME_ENDPOINTS),
    applies_to=("value_counts",),
)
def dataframe_dropna_value_counts(context: GuaranteeCalculationContext) -> Any:
    return dropna_value_counts(context)


@multi_guarantee(
    guarantee_id="dataframe-dropna-rows",
    api_endpoints=tuple(f"{api}.dropna" for api in DATAFRAME_ENDPOINTS),
    applies_to=("row_count", "shape"),
)
def dataframe_dropna_rows(context: GuaranteeCalculationContext) -> Any:
    return dropna_rows(context)
