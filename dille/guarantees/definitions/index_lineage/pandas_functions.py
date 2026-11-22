"""Guarantees of the `index_lineage` and `index_name` of pandas functions that keep or replace the index of their input."""

from typing import Any

import astroid.nodes as nodes

from dille.guarantees.calculator import GuaranteeCalculationContext
from dille.guarantees.calculators.index_lineage import (
    INDEX_NAME,
    INDEX_PROPERTIES,
    Unknown,
    fresh_index_property,
    inherit_index_property,
    resolve_index_name,
)
from dille.guarantees.decorators import guarantee


@guarantee(
    guarantee_id="IL-0015",
    api_endpoint="pandas.get_dummies",
    applies_to=INDEX_PROPERTIES,
)
def get_dummies_index(context: GuaranteeCalculationContext) -> Any:
    """Encoding replaces columns by indicator columns, and keeps every row with its index entry."""
    kwargs = context.state.node_kwarg_resolver.get(context.node)
    data = kwargs.get(keyword="data", obj_type=nodes.NodeNG)
    index_property = inherit_index_property(context, data=data)
    return index_property


@guarantee(
    guarantee_id="IL-0016",
    api_endpoint="pandas.to_numeric",
    applies_to=INDEX_PROPERTIES,
)
def to_numeric_index(context: GuaranteeCalculationContext) -> Any:
    """
    Converting a Series keeps its index. Converting an array (or a list) returns an array, which the lineage of the
    input already describes as having no index.
    """
    kwargs = context.state.node_kwarg_resolver.get(context.node)
    data = kwargs.get(keyword="arg", obj_type=nodes.NodeNG)
    index_property = inherit_index_property(context, data=data)
    return index_property


@guarantee(
    guarantee_id="IL-0017",
    api_endpoint="pandas.melt",
    applies_to=INDEX_PROPERTIES,
)
def melt_index(context: GuaranteeCalculationContext) -> Any:
    """
    Melting stacks the value columns, which gives a new default index (`ignore_index=True`, the default). Otherwise, the
    index entries of the input repeat once per value column, so the index is unknown, but its name is kept.
    """
    kwargs = context.state.node_kwarg_resolver.get(context.node)
    ignores_index = kwargs.get_const(keyword="ignore_index") is not False
    if ignores_index:
        index_property = fresh_index_property(context)
        return index_property
    if context.property_name == INDEX_NAME:
        frame = kwargs.get(keyword="frame", obj_type=nodes.NodeNG)
        name = resolve_index_name(context, node=frame)
        return name
    lineage = Unknown()
    return lineage
