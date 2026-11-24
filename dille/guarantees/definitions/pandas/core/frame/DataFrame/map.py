"""
Guarantees of `DataFrame.map` and its former name `DataFrame.applymap` (renamed in pandas 2.1), which apply a function
to every value. A Series obtained by selecting a column resolves to these endpoints as well, so a dict mapper is
supported like `Series.map` supports it. The value statistics follow from mapping the `value_counts` keys, which is
feasible for literal dicts and statically evaluable functions (e.g., `str.lower` or `lambda x: x * 2`).
"""

from typing import Any

from dille.guarantees.calculator import GuaranteeCalculationContext
from dille.guarantees.calculators.basics import inherit_property
from dille.guarantees.calculators.index_lineage import INDEX_PROPERTIES
from dille.guarantees.calculators.index_lineage_helpers import inherit_index_property
from dille.guarantees.calculators.subscript import is_series_subscript
from dille.guarantees.calculators.value_mapping import MAPPED_VALUE_PROPERTIES, map_elementwise
from dille.guarantees.decorators import multi_guarantee, multi_non_derivable_guarantee
from dille.guarantees.definitions.pandas.core.frame.DataFrame.util import get_method_endpoints, get_self

_MAP_ENDPOINTS = (*get_method_endpoints(method="map"), *get_method_endpoints(method="applymap"))


@multi_guarantee(
    guarantee_id="DF-0057",
    api_endpoints=_MAP_ENDPOINTS,
    applies_to=("columns", "column_count", "row_count", "shape"),
)
def dataframe_map_structure(context: GuaranteeCalculationContext) -> Any:
    """Mapping values keeps every row and column."""
    return inherit_property(context, data_parameter="self")


@multi_guarantee(
    guarantee_id="DF-0058",
    api_endpoints=_MAP_ENDPOINTS,
    applies_to=MAPPED_VALUE_PROPERTIES,
)
def dataframe_map_value_statistics(context: GuaranteeCalculationContext) -> Any:
    """Evaluates the mapper on every distinct value of the column, honouring `na_action`, and re-aggregates."""
    df_self = get_self(context)
    kwargs = context.state.node_kwarg_resolver.get(context.node)
    na_action = kwargs.get_const(keyword="na_action")
    is_series = is_series_subscript(context, node=df_self)
    mapped = map_elementwise(
        context,
        node=df_self,
        column=context.target_column,
        mapper=kwargs.get_node(keyword="func"),
        na_action=na_action,
        allows_dict=is_series,
    )
    prop = mapped.get_property(context.property_name)
    return prop


@multi_non_derivable_guarantee(
    guarantee_id="DF-0059",
    api_endpoints=_MAP_ENDPOINTS,
    applies_to=("spearman",),
    reason="An arbitrary elementwise function changes the ranks of the values unless it is monotone",
)
def dataframe_map_correlation() -> None:
    """Whether a function is monotone on the values is not analyzed."""


@multi_guarantee(
    guarantee_id="DF-0091",
    api_endpoints=_MAP_ENDPOINTS,
    applies_to=INDEX_PROPERTIES,
)
def dataframe_map_index(context: GuaranteeCalculationContext) -> Any:
    """Mapping the values element-wise keeps every row with its index entry."""
    index_property = inherit_index_property(context, data=get_self(context))
    return index_property
