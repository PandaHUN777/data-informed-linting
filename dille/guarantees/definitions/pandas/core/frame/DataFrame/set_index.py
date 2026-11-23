"""Guarantees of `DataFrame.set_index`, which moves key columns to the index (or sets arrays as the index)."""

from collections.abc import Hashable
from typing import Any

import astroid.nodes as nodes

from dille.astroid_tools.kwargs.util import argument_equals
from dille.astroid_tools.types import AstroidName
from dille.guarantees.calculator import GuaranteeCalculationContext
from dille.guarantees.calculators.index_lineage import INDEX_NAME, INDEX_PROPERTIES, SameAs, Unknown, get_origin
from dille.guarantees.calculators.index_lineage_helpers import is_unique_column
from dille.guarantees.decorators import multi_guarantee
from dille.guarantees.definitions.pandas.core.frame.DataFrame.util import get_method_endpoints, get_self, inherit_column_subset
from dille.guarantees.guarantee_not_implemented_error import GuaranteeNotImplementedError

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


@multi_guarantee(
    guarantee_id="DF-0011",
    api_endpoints=_SET_INDEX_ENDPOINTS,
    applies_to=INDEX_PROPERTIES,
)
def dataframe_set_index_index(context: GuaranteeCalculationContext) -> Any:
    """
    A single key column becomes the index, which is named after it. It is a tracked index of its own if its values are
    provably unique and never missing (see `is_unique_column`). Several keys (or `append=True`) give a MultiIndex, whose
    joint uniqueness is not known, and keys that are arrays are not resolved; such an index is unknown.
    """
    kwargs = context.state.node_kwarg_resolver.get(context.node)
    key = get_set_index_key(context, node=context.node)
    is_single_key = key is not None and argument_equals(kwargs, keyword="append", expected=False)
    if not is_single_key and context.property_name == INDEX_NAME:
        raise GuaranteeNotImplementedError("The names of a MultiIndex, or of an index set from an array, are not resolved")
    if not is_single_key:
        lineage = Unknown()
        return lineage
    if context.property_name == INDEX_NAME:
        name = key
        return name
    is_unique = is_unique_column(context, frame=get_self(context), column=key)
    lineage = SameAs(origin=get_origin(context)) if is_unique else Unknown()
    return lineage


def get_set_index_key(context: GuaranteeCalculationContext, *, node: nodes.Call) -> Hashable | None:
    """
    Resolves the column label of the only key of a `set_index` call `node`, or `None` for several keys or a key that is
    an array (or Series) rather than a column of the frame.
    """
    kwargs = context.state.node_kwarg_resolver.get(node)
    keys_node = kwargs.get_node(keyword="keys")
    if isinstance(keys_node, AstroidName):
        keys_node = context.state.data_tracer.resolve_to_assigned_value_node(keys_node)
    key_nodes = keys_node.elts if isinstance(keys_node, nodes.List | nodes.Tuple) else [keys_node]
    if len(key_nodes) != 1:
        # Several keys make a MultiIndex.
        return None
    key_node = key_nodes[0]
    if isinstance(key_node, AstroidName):
        key_node = context.state.data_tracer.resolve_to_assigned_value_node(key_node)
    if not isinstance(key_node, nodes.Const):
        # An array or Series sets the index without being a column of the frame.
        return None
    key = key_node.value
    return key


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
