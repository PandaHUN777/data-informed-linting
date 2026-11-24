"""
Guarantees of `DataFrame.interpolate`, which fills missing values from the neighbouring values in row order. Columns
without missing values are unchanged; the interpolated values (and whether leading missing values remain) depend on
the row order, so the statistics of a column with missing values are not derivable.
"""

from typing import Any

from dille.guarantees.calculator import GuaranteeCalculationContext
from dille.guarantees.calculators.basics import any_column_has_missing_values, inherit_property
from dille.guarantees.calculators.index_lineage import INDEX_PROPERTIES
from dille.guarantees.calculators.index_lineage_helpers import inherit_index_property
from dille.guarantees.decorators import multi_guarantee, multi_non_derivable_guarantee
from dille.guarantees.definitions.pandas.core.frame.DataFrame.util import get_method_endpoints, get_self

_INTERPOLATE_ENDPOINTS = get_method_endpoints(method="interpolate")
_COLUMN_STATISTICS = ("nunique", "value_counts", "hasna")
_REASON = "Interpolated values (and whether leading missing values remain) depend on the neighbouring values in row order"


@multi_guarantee(
    guarantee_id="DF-0047",
    api_endpoints=_INTERPOLATE_ENDPOINTS,
    applies_to=("columns", "column_count", "row_count", "shape", "dtype"),
)
def dataframe_interpolate_structure(context: GuaranteeCalculationContext) -> Any:
    """Interpolation fills values in place, so every row and column is kept."""
    return inherit_property(context, data_parameter="self")


@multi_guarantee(
    guarantee_id="DF-0048",
    api_endpoints=_INTERPOLATE_ENDPOINTS,
    applies_to=_COLUMN_STATISTICS,
    precondition=lambda context: not _target_column_has_missing_values(context),
)
def dataframe_interpolate_complete_column(context: GuaranteeCalculationContext) -> Any:
    """Nothing is interpolated in a column without missing values (so `hasna` is trivially `False`)."""
    return inherit_property(context, data_parameter="self")


@multi_non_derivable_guarantee(
    guarantee_id="DF-0049",
    api_endpoints=_INTERPOLATE_ENDPOINTS,
    applies_to=_COLUMN_STATISTICS,
    precondition=lambda context: _target_column_has_missing_values(context),
    reason=_REASON,
)
def dataframe_interpolate_column_with_missing_values() -> None:
    """The values that fill the gaps are interpolated from their neighbours."""


@multi_guarantee(
    guarantee_id="DF-0050",
    api_endpoints=_INTERPOLATE_ENDPOINTS,
    applies_to=("spearman",),
    precondition=lambda context: not any_column_has_missing_values(context, data_parameter="self"),
)
def dataframe_interpolate_complete_correlation(context: GuaranteeCalculationContext) -> Any:
    """Without missing values, nothing is interpolated, so the correlations are unchanged."""
    return inherit_property(context, data_parameter="self")


@multi_non_derivable_guarantee(
    guarantee_id="DF-0051",
    api_endpoints=_INTERPOLATE_ENDPOINTS,
    applies_to=("spearman",),
    precondition=lambda context: any_column_has_missing_values(context, data_parameter="self"),
    reason=_REASON,
)
def dataframe_interpolate_correlation() -> None:
    """Correlations are calculated against every column, so interpolating any column affects all of them."""


@multi_guarantee(
    guarantee_id="DF-0089",
    api_endpoints=_INTERPOLATE_ENDPOINTS,
    applies_to=INDEX_PROPERTIES,
)
def dataframe_interpolate_index(context: GuaranteeCalculationContext) -> Any:
    """Interpolating missing values keeps every row with its index entry."""
    index_property = inherit_index_property(context, data=get_self(context))
    return index_property


def _target_column_has_missing_values(context: GuaranteeCalculationContext) -> bool:
    df_self = get_self(context)
    hasna = context.state.property_resolver.get_property(node=df_self, property="hasna", column_name=context.target_column)
    has_missing_values = bool(hasna)
    return has_missing_values
