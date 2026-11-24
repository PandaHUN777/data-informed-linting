"""
Guarantees of `DataFrame.pop`, which removes a column from the frame and returns it. The removal from the frame is an
in-place mutation that is not traced, so the frame keeps the column in the analysis (#74); these guarantees describe the
returned column.
"""

from typing import Any

from dille.guarantees.calculator import GuaranteeCalculationContext
from dille.guarantees.calculators.index_lineage import INDEX_PROPERTIES
from dille.guarantees.calculators.index_lineage_helpers import inherit_index_property
from dille.guarantees.decorators import multi_guarantee
from dille.guarantees.definitions.pandas.core.frame.DataFrame.util import get_method_endpoints, get_self
from dille.guarantees.util import select_target_columns

_POP_ENDPOINTS = get_method_endpoints(method="pop")


@multi_guarantee(
    guarantee_id="DF-0041",
    api_endpoints=_POP_ENDPOINTS,
    applies_to=("columns", "column_count", "row_count", "shape", "nunique", "value_counts", "hasna", "dtype", "spearman"),
)
def dataframe_pop(context: GuaranteeCalculationContext) -> Any:
    """
    The result is the popped column `item`, which Dille models as a single-column frame. Its properties are those of
    that column of the caller; its correlations are restricted to itself, as it is the only column of the result.
    """
    kwargs = context.state.node_kwarg_resolver.get(context.node)
    item = kwargs.get_const(keyword="item")
    columns = [item]
    if context.property_name == "columns":
        target_columns = select_target_columns(context, columns)
        return target_columns
    if context.property_name == "column_count":
        # The result is a Series, a single column.
        return 1
    df_self = get_self(context)
    if context.target_column is not None and context.target_column != item:
        raise KeyError(f"Column {context.target_column!r} is not part of the popped column")
    prop = context.state.property_resolver.get_property(node=df_self, property=context.property_name, column_name=item)
    if context.property_name != "spearman":
        return prop
    restricted_correlation = {column: value for column, value in prop.items() if column == item}
    return restricted_correlation


@multi_guarantee(
    guarantee_id="DF-0092",
    api_endpoints=_POP_ENDPOINTS,
    applies_to=INDEX_PROPERTIES,
)
def dataframe_pop_index(context: GuaranteeCalculationContext) -> Any:
    """The popped column keeps the index of the frame."""
    index_property = inherit_index_property(context, data=get_self(context))
    return index_property
