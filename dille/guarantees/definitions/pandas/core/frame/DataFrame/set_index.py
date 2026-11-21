"""Guarantees of `DataFrame.set_index`, which moves key columns to the index (or sets arrays as the index)."""

from typing import Any

import astroid.nodes as nodes

from dille.astroid_tools.types import AstroidName
from dille.guarantees.calculator import GuaranteeCalculationContext
from dille.guarantees.decorators import multi_guarantee
from dille.guarantees.definitions.pandas.core.frame.DataFrame.util import get_method_endpoints, get_self, inherit_column_subset

_SET_INDEX_ENDPOINTS = get_method_endpoints(method="set_index")


@multi_guarantee(
    guarantee_id="DF-0042",
    api_endpoints=_SET_INDEX_ENDPOINTS,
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
def dataframe_set_index(context: GuaranteeCalculationContext) -> Any:
    """
    With `drop=True` (the default), the key columns are removed from the columns; keys passed as arrays or Series
    remove nothing. The remaining columns are unchanged, and their correlations only include the remaining columns.
    """
    df_self = get_self(context)
    self_columns = context.state.property_resolver.get_property(node=df_self, property="columns")
    columns = list(self_columns)
    kwargs = context.state.node_kwarg_resolver.get(context.node)
    drops_keys = kwargs.get_const(keyword="drop") is not False
    remaining_columns = columns
    if drops_keys:
        key_columns = _get_key_columns(context, columns=columns)
        remaining_columns = [column for column in columns if column not in key_columns]
    prop = inherit_column_subset(context, data=df_self, columns=remaining_columns)
    return prop


def _get_key_columns(context: GuaranteeCalculationContext, *, columns: list[Any]) -> list[Any]:
    """Resolves the keys that are column labels; keys that are arrays or Series are not columns of the frame."""
    kwargs = context.state.node_kwarg_resolver.get(context.node)
    keys_node = kwargs.get_node(keyword="keys")
    if isinstance(keys_node, AstroidName):
        keys_node = context.state.data_tracer.resolve_to_assigned_value_node(keys_node)
    key_nodes = keys_node.elts if isinstance(keys_node, nodes.List | nodes.Tuple) else [keys_node]
    key_columns = list()
    for key_node in key_nodes:
        if isinstance(key_node, AstroidName):
            key_node = context.state.data_tracer.resolve_to_assigned_value_node(key_node)
        if not isinstance(key_node, nodes.Const):
            # An array or Series, which sets the index without removing a column.
            continue
        if key_node.value not in columns:
            raise KeyError(f"None of [{key_node.value!r}] are in the columns")
        key_columns.append(key_node.value)
    return key_columns
