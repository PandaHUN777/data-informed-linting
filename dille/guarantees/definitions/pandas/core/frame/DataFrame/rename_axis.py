"""Guarantees of `DataFrame.rename_axis`, which only renames the index or the columns axis, so every property is kept."""

from collections.abc import Hashable
from typing import Any

from dille.astroid_tools.kwargs.enriched_kwargs import EnrichedKwargs
from dille.astroid_tools.static_values import resolve_static_value
from dille.guarantees.calculator import GuaranteeCalculationContext
from dille.guarantees.calculators.basics import inherit_property
from dille.guarantees.calculators.index_lineage import (
    INDEX_LINEAGE,
    INDEX_PROPERTIES,
    resolve_index_lineage,
    resolve_index_name,
)
from dille.guarantees.decorators import multi_guarantee
from dille.guarantees.definitions.pandas.core.frame.DataFrame.util import get_dataframe_axis, get_method_endpoints, get_self
from dille.guarantees.guarantee_not_implemented_error import GuaranteeNotImplementedError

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


@multi_guarantee(
    guarantee_id="DF-0096",
    api_endpoints=_RENAME_AXIS_ENDPOINTS,
    applies_to=INDEX_PROPERTIES,
)
def dataframe_rename_axis_index(context: GuaranteeCalculationContext) -> Any:
    """
    Renaming an axis keeps the index entries. The index is renamed by `mapper` along the rows (the default axis) or by
    `index`, which may also map the old name through a dict; a function that maps it is not resolved.
    """
    df_self = get_self(context)
    if context.property_name == INDEX_LINEAGE:
        lineage = resolve_index_lineage(context, node=df_self)
        return lineage
    kwargs = context.state.node_kwarg_resolver.get(context.node)
    if not kwargs.is_default_kwarg(keyword="index"):
        old_name = resolve_index_name(context, node=df_self)
        name = _rename_index(context, kwargs=kwargs, old_name=old_name)
        return name
    renames_index = not kwargs.is_default_kwarg(keyword="mapper") and get_dataframe_axis(kwargs) == 0
    if not renames_index:
        name = resolve_index_name(context, node=df_self)
        return name
    name = resolve_static_value(context.state.data_tracer, node=kwargs.get_node(keyword="mapper"))
    if not isinstance(name, Hashable):
        raise GuaranteeNotImplementedError("Only a scalar mapper renames the index")
    return name


def _rename_index(context: GuaranteeCalculationContext, *, kwargs: EnrichedKwargs, old_name: Hashable) -> Hashable:
    """Applies the `index` argument to the old name of the index: a new name, or a dict that maps the old name."""
    value = resolve_static_value(context.state.data_tracer, node=kwargs.get_node(keyword="index"))
    if isinstance(value, dict):
        name = value.get(old_name, old_name)
        return name
    if not isinstance(value, Hashable):
        raise GuaranteeNotImplementedError("A function that renames the index is not resolved")
    return value
