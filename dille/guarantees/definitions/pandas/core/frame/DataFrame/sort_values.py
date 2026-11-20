"""Guarantees of `DataFrame.sort_values`, which permutes the rows (or, with `axis=1`, the columns)."""

from typing import Any

from dille.guarantees.calculator import GuaranteeCalculationContext
from dille.guarantees.calculators.basics import inherit_property
from dille.guarantees.decorators import multi_guarantee
from dille.guarantees.definitions.pandas.core.frame.DataFrame.util import get_dataframe_axis, get_method_endpoints
from dille.guarantees.non_derivable_guarantee import GuaranteeNotDerivableError

_SORT_VALUES_ENDPOINTS = get_method_endpoints(method="sort_values")


@multi_guarantee(
    guarantee_id="DF-0043",
    api_endpoints=_SORT_VALUES_ENDPOINTS,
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
def dataframe_sort_values(context: GuaranteeCalculationContext) -> Any:
    """
    A permutation of the rows changes neither the values of a column nor how they pair with other columns. Sorting the
    columns by the values of a row (`axis=1`) keeps the same columns, but in an order that depends on the data.
    """
    kwargs = context.state.node_kwarg_resolver.get(context.node)
    axis = get_dataframe_axis(kwargs)
    is_ordered_columns = context.property_name == "columns" and context.target_column is None
    if axis == 1 and is_ordered_columns:
        raise GuaranteeNotDerivableError(context, reason="Sorting along the columns orders them by the values of a row")
    prop = inherit_property(context, data_parameter="self")
    return prop
