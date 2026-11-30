"""Guarantees of the `pandas.Series` constructor."""

from typing import Any

import astroid.nodes as nodes

from dille.astroid_tools.kwargs.util import is_given
from dille.astroid_tools.types import AstroidName
from dille.guarantees.calculator import GuaranteeCalculationContext
from dille.guarantees.calculators.index_lineage import INDEX_PROPERTIES, is_index_attribute
from dille.guarantees.decorators import multi_guarantee
from dille.guarantees.definitions.pandas.core.index_util import calculate_constructor_index_property
from dille.guarantees.definitions.pandas.core.series.Series.util import SERIES_ENDPOINTS
from dille.guarantees.guarantee_not_implemented_error import GuaranteeNotImplementedError


@multi_guarantee(
    guarantee_id="SER-0003",
    api_endpoints=SERIES_ENDPOINTS,
    applies_to=("row_count", "shape"),
)
def series_constructor_shape(context: GuaranteeCalculationContext) -> int | tuple[int]:
    """
    A Series has one value per element of `data`: a list, tuple, or dict literal, or a dataset (e.g., an array or
    another Series). With a scalar `data`, it has one value per entry of `index` (a literal, or the index of a frame).
    A given `index` always determines the length: data without an index must have as many values, and data with one
    (e.g., a Series or a dict) is reindexed to it.
    """
    length = _get_length(context)
    if context.property_name == "row_count":
        return length
    shape = (length,)
    return shape


@multi_guarantee(
    guarantee_id="SER-0004",
    api_endpoints=SERIES_ENDPOINTS,
    applies_to=INDEX_PROPERTIES,
)
def series_constructor_index(context: GuaranteeCalculationContext) -> Any:
    """
    Like a DataFrame, a Series takes its index from `index`, keeps the index of a Series, and gets a new default index
    for data without an index (an array, a list, or a scalar, which gives a single row). A dict gives its keys as index
    entries, which are not resolved.
    """
    index_property = calculate_constructor_index_property(context, is_series=True)
    return index_property


def _get_length(context: GuaranteeCalculationContext) -> int:
    kwargs = context.state.node_kwarg_resolver.get(context.node)
    if is_given(kwargs, keyword="index") and _is_resolvable_index(kwargs.get_value(keyword="index")):
        length = _get_index_length(context)
        return length
    if not is_given(kwargs, keyword="data"):
        length = _get_index_length(context)
        return length
    data = kwargs.get_node(keyword="data")
    value = data
    if isinstance(data, AstroidName):
        value = context.state.data_tracer.resolve_to_assigned_value_node(data)
    if isinstance(value, nodes.List | nodes.Tuple | nodes.Set):
        length = len(value.elts)
        return length
    if isinstance(value, nodes.Dict):
        length = len(value.items)
        return length
    if isinstance(value, nodes.Const):
        length = _get_index_length(context)
        return length
    length = context.state.property_resolver.get_property(node=data, property="row_count")
    return length


def _get_index_length(context: GuaranteeCalculationContext) -> int:
    kwargs = context.state.node_kwarg_resolver.get(context.node)
    if not is_given(kwargs, keyword="index"):
        # A scalar without an index gives a single value; without data, the Series is empty.
        has_data = is_given(kwargs, keyword="data")
        length = 1 if has_data else 0
        return length
    index = kwargs.get_value(keyword="index")
    if is_index_attribute(index):
        # The index of a frame has one entry per row.
        length = context.state.property_resolver.get_property(node=index.expr, property="row_count")
        return length
    if not isinstance(index, nodes.List | nodes.Tuple):
        raise GuaranteeNotImplementedError("The length of a computed index is not resolved")
    length = len(index.elts)
    return length


def _is_resolvable_index(index: nodes.NodeNG) -> bool:
    is_resolvable = is_index_attribute(index) or isinstance(index, nodes.List | nodes.Tuple)
    return is_resolvable
