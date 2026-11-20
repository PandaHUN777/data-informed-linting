"""Guarantees of `DataFrame.bfill`, which fills missing values with the next valid value in row order."""

from typing import Any

from dille.guarantees.calculator import GuaranteeCalculationContext
from dille.guarantees.calculators.basics import inherit_property
from dille.guarantees.decorators import multi_guarantee, multi_non_derivable_guarantee
from dille.guarantees.definitions.pandas.core.frame.DataFrame.util import get_method_endpoints, get_self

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
    applies_to=("value_counts",),
    precondition=lambda context: not _target_column_has_missing_values(context),
)
def dataframe_bfill_complete_column(context: GuaranteeCalculationContext) -> Any:
    """Nothing is filled in a column without missing values."""
    return inherit_property(context, data_parameter="self")


@multi_non_derivable_guarantee(
    guarantee_id="DF-0065",
    api_endpoints=_BFILL_ENDPOINTS,
    applies_to=("value_counts",),
    precondition=lambda context: _target_column_has_missing_values(context),
    reason="Fill values come from the next valid row, which depends on the row order of missing and present values",
)
def dataframe_bfill_column_with_missing_values() -> None:
    """Which values are repeated depends on where the missing values are."""


def _target_column_has_missing_values(context: GuaranteeCalculationContext) -> bool:
    df_self = get_self(context)
    hasna = context.state.property_resolver.get_property(node=df_self, property="hasna", column_name=context.target_column)
    has_missing_values = bool(hasna)
    return has_missing_values
