"""
Guarantees of `DataFrame.bfill`, which fills missing values with the next valid value in row order (or, with `axis=1`,
with the next valid value in the row). Which rows are filled, and with which values, depends on where the missing values
are, so most statistics of a column with missing values are not derivable.
"""

from typing import Any

from dille.guarantees.calculator import GuaranteeCalculationContext
from dille.guarantees.calculators.basics import any_column_has_missing_values, inherit_property
from dille.guarantees.calculators.index_lineage import INDEX_PROPERTIES
from dille.guarantees.calculators.index_lineage_helpers import inherit_index_property
from dille.guarantees.decorators import multi_guarantee, multi_non_derivable_guarantee
from dille.guarantees.definitions.pandas.core.frame.DataFrame.util import get_dataframe_axis, get_method_endpoints, get_self

_BFILL_ENDPOINTS = get_method_endpoints(method="bfill")


@multi_guarantee(
    guarantee_id="DF-0063",
    api_endpoints=_BFILL_ENDPOINTS,
    applies_to=("columns", "column_count", "row_count", "shape"),
)
def dataframe_bfill_structure(context: GuaranteeCalculationContext) -> Any:
    """Filling values in place keeps every row and column."""
    return inherit_property(context, data_parameter="self")


@multi_guarantee(
    guarantee_id="DF-0064",
    api_endpoints=_BFILL_ENDPOINTS,
    applies_to=("value_counts", "nunique", "hasna"),
    precondition=lambda context: not _target_column_has_missing_values(context),
)
def dataframe_bfill_complete_column(context: GuaranteeCalculationContext) -> Any:
    """Nothing is filled in a column without missing values."""
    return inherit_property(context, data_parameter="self")


@multi_non_derivable_guarantee(
    guarantee_id="DF-0065",
    api_endpoints=_BFILL_ENDPOINTS,
    applies_to=("value_counts", "hasna"),
    precondition=lambda context: _target_column_has_missing_values(context),
    reason="Fill values come from the next valid value, which depends on the order of missing and present values",
)
def dataframe_bfill_column_with_missing_values() -> None:
    """
    Which values are repeated depends on where the missing values are. Trailing missing values have no next valid value
    and remain missing, so `hasna` depends on the row order as well.
    """


@multi_guarantee(
    guarantee_id="DF-0068",
    api_endpoints=_BFILL_ENDPOINTS,
    applies_to=("nunique",),
    precondition=lambda context: _target_column_has_missing_values(context) and not _fills_along_columns(context),
)
def dataframe_bfill_distinct_values(context: GuaranteeCalculationContext) -> Any:
    """
    Filling along the rows copies values of the same column into its missing entries, so it never adds a value. It does
    not remove one either, because only missing entries are overwritten. The distinct values are therefore unchanged.
    """
    return inherit_property(context, data_parameter="self")


@multi_non_derivable_guarantee(
    guarantee_id="DF-0069",
    api_endpoints=_BFILL_ENDPOINTS,
    applies_to=("nunique",),
    precondition=lambda context: _target_column_has_missing_values(context) and _fills_along_columns(context),
    reason="With axis=1, missing values are filled with values of the next column, which depend on the joint distribution",
)
def dataframe_bfill_distinct_values_along_columns() -> None:
    """The values that are copied from other columns depend on the rows in which the target column is missing."""


@multi_guarantee(
    guarantee_id="DF-0070",
    api_endpoints=_BFILL_ENDPOINTS,
    applies_to=("spearman",),
    precondition=lambda context: not any_column_has_missing_values(context, data_parameter="self"),
)
def dataframe_bfill_complete_correlation(context: GuaranteeCalculationContext) -> Any:
    """Correlations are calculated against every column, so they are unchanged only if nothing is filled at all."""
    return inherit_property(context, data_parameter="self")


@multi_non_derivable_guarantee(
    guarantee_id="DF-0071",
    api_endpoints=_BFILL_ENDPOINTS,
    applies_to=("spearman",),
    precondition=lambda context: any_column_has_missing_values(context, data_parameter="self"),
    reason="The filled values change the ranks of the filled rows, depending on how they pair with other columns",
)
def dataframe_bfill_correlation() -> None:
    """Some column has missing values, which are filled depending on the row order."""


@multi_guarantee(
    guarantee_id="DF-0080",
    api_endpoints=_BFILL_ENDPOINTS,
    applies_to=INDEX_PROPERTIES,
)
def dataframe_bfill_index(context: GuaranteeCalculationContext) -> Any:
    """Filling missing values backwards, along either axis, keeps every row with its index entry."""
    index_property = inherit_index_property(context, data=get_self(context))
    return index_property


def _target_column_has_missing_values(context: GuaranteeCalculationContext) -> bool:
    df_self = get_self(context)
    hasna = context.state.property_resolver.get_property(node=df_self, property="hasna", column_name=context.target_column)
    has_missing_values = bool(hasna)
    return has_missing_values


def _fills_along_columns(context: GuaranteeCalculationContext) -> bool:
    kwargs = context.state.node_kwarg_resolver.get(context.node)
    axis = get_dataframe_axis(kwargs)
    fills_along_columns = axis == 1
    return fills_along_columns
