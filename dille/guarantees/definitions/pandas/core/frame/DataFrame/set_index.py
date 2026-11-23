"""Guarantees of `DataFrame.set_index`, which moves key columns to the index (or sets arrays as the index)."""

from collections.abc import Hashable
from typing import Any

import astroid.nodes as nodes

from dille.astroid_tools.kwargs.util import argument_equals
from dille.astroid_tools.types import AstroidName
from dille.guarantees.calculator import GuaranteeCalculationContext
from dille.guarantees.calculators.index_lineage import INDEX_NAME, INDEX_PROPERTIES, SameAs, Unknown, get_origin
from dille.guarantees.decorators import multi_guarantee
from dille.guarantees.definitions.pandas.core.frame.DataFrame.util import get_method_endpoints, get_self, inherit_column_subset
from dille.guarantees.guarantee_not_implemented_error import GuaranteeNotImplementedError
from dille.guarantees.util import get_value_counts_dict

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
    provably unique and never missing (see `_is_unique_column`). Several keys (or `append=True`) give a MultiIndex, and
    keys that are arrays are not columns of the frame; neither is supported.
    """
    kwargs = context.state.node_kwarg_resolver.get(context.node)
    key = get_set_index_key(context, node=context.node)
    if not argument_equals(kwargs, keyword="append", expected=False):
        raise GuaranteeNotImplementedError("Appending a key to the index gives a MultiIndex, which is not supported")
    if context.property_name == INDEX_NAME:
        name = key
        return name
    is_unique = _is_unique_column(context, frame=get_self(context), column=key)
    lineage = SameAs(origin=get_origin(context)) if is_unique else Unknown()
    return lineage


def get_set_index_key(context: GuaranteeCalculationContext, *, node: nodes.Call) -> Hashable:
    """
    Resolves the column label of the only key of a `set_index` call `node`. Several keys (a MultiIndex) and a key that
    is an array (or Series) rather than a column of the frame are not supported.
    """
    kwargs = context.state.node_kwarg_resolver.get(node)
    keys_node = kwargs.get_node(keyword="keys")
    if isinstance(keys_node, AstroidName):
        keys_node = context.state.data_tracer.resolve_to_assigned_value_node(keys_node)
    key_nodes = keys_node.elts if isinstance(keys_node, nodes.List | nodes.Tuple) else [keys_node]
    if len(key_nodes) != 1:
        raise GuaranteeNotImplementedError("Several keys give a MultiIndex, which is not supported")
    key_node = key_nodes[0]
    if isinstance(key_node, AstroidName):
        key_node = context.state.data_tracer.resolve_to_assigned_value_node(key_node)
    if not isinstance(key_node, nodes.Const):
        raise GuaranteeNotImplementedError("A key that is an array or a Series, not a column of the frame, is not supported")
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


def _is_unique_column(context: GuaranteeCalculationContext, *, frame: nodes.NodeNG, column: Hashable) -> bool:
    """
    Tests whether the values of a column of `frame` are provably unique and never missing, so that they can serve as a
    tracked index (e.g., as the key of `set_index`). Resolving the properties of the column raises if they are not
    derivable.

    Besides `nunique == row_count`, the value counts must sum to `row_count`. Under the sampling design decision, the
    statistics of a sample describe the sampled population, so `nunique` alone can coincide with the size of a sample of
    a column with duplicates. The value counts rule this out, except for a sample of the population's size drawn with
    replacement after a new index was set (e.g., `resample(df).reset_index(drop=True)`), whose statistics are those of
    the population.
    """
    resolver = context.state.property_resolver
    row_count = resolver.get_property(node=frame, property="row_count", prop_type=int)
    # TODO: Some calculations return NumPy booleans, so the value is converted before comparing it by identity (#76).
    has_missing_values = bool(resolver.get_property(node=frame, property="hasna", column_name=column))
    nunique = resolver.get_property(node=frame, property="nunique", column_name=column)
    value_counts = get_value_counts_dict(context, node=frame, column=column)
    is_unique = not has_missing_values and nunique == row_count and sum(value_counts.values()) == row_count
    return is_unique
