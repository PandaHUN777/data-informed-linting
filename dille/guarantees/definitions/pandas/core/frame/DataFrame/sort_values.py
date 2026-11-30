"""Guarantees of `DataFrame.sort_values`, which permutes the rows (or, with `axis=1`, the columns)."""

from typing import Any

from dille.guarantees.calculator import GuaranteeCalculationContext
from dille.guarantees.calculators.basics import inherit_property
from dille.guarantees.calculators.index_lineage import INDEX_PROPERTIES
from dille.guarantees.calculators.index_lineage_helpers import fresh_index_property, inherit_index_property
from dille.guarantees.decorators import multi_guarantee
from dille.guarantees.definitions.pandas.core.frame.DataFrame.util import (
    get_dataframe_axis,
    get_method_endpoints,
    get_self,
    ignores_index,
)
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


@multi_guarantee(
    guarantee_id="DF-0027",
    api_endpoints=_SORT_VALUES_ENDPOINTS,
    applies_to=INDEX_PROPERTIES,
)
def dataframe_sort_values_index(context: GuaranteeCalculationContext) -> Any:
    """
    Sorting the rows permutes them, which keeps their index entries, unless `ignore_index` replaces the index by a
    default index. Sorting the columns (`axis=1`) keeps the index, as `ignore_index` then relabels the columns.
    """
    kwargs = context.state.node_kwarg_resolver.get(context.node)
    df_self = get_self(context)
    if get_dataframe_axis(kwargs) == 1:
        index_property = inherit_index_property(context, data=df_self)
        return index_property
    if ignores_index(kwargs):
        index_property = fresh_index_property(context)
        return index_property
    index_property = inherit_index_property(context, data=df_self)
    return index_property
