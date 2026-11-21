"""Guarantees of `DataFrame.rename_axis`, which only renames the index or the columns axis, so every property is kept."""

from typing import Any

from dille.guarantees.calculator import GuaranteeCalculationContext
from dille.guarantees.calculators.basics import inherit_property
from dille.guarantees.decorators import multi_guarantee
from dille.guarantees.definitions.pandas.core.frame.DataFrame.util import get_method_endpoints

_RENAME_AXIS_ENDPOINTS = get_method_endpoints(method="rename_axis")


@multi_guarantee(
    guarantee_id="DF-0044",
    api_endpoints=_RENAME_AXIS_ENDPOINTS,
    applies_to=(
        "columns",
        "column_count",
        "row_count",
        "shape",
        "nunique",
        "value_counts",
        "hasna",
        "dtype",
        "spearman",
    ),
)
def dataframe_rename_axis_inherited_properties(context: GuaranteeCalculationContext) -> Any:
    """Renaming an axis keeps every row and column, their labels, and their values."""
    return inherit_property(context, data_parameter="self")
