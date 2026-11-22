"""
Guarantees of the `index_lineage` and `index_name` of DataFrame and Series methods, which keep the index of the frame
they are called on, keep a subset of its entries, or replace it.
"""

from collections.abc import Hashable
from typing import Any

import astroid.nodes as nodes

from dille.astroid_tools.kwargs.enriched_kwargs import EnrichedKwargs
from dille.astroid_tools.kwargs.util import is_given
from dille.astroid_tools.static_values import resolve_static_value
from dille.guarantees.calculator import GuaranteeCalculationContext
from dille.guarantees.calculators.index_lineage import (
    INDEX_NAME,
    INDEX_PROPERTIES,
    SameAs,
    Unknown,
    fresh_index_property,
    get_origin,
    inherit_index_property,
    is_index_attribute,
    is_unique_column,
    resolve_index_lineage,
    resolve_index_name,
    subset_index_property,
)
from dille.guarantees.decorators import multi_guarantee
from dille.guarantees.definitions.pandas.core.frame.DataFrame.drop import removes_rows
from dille.guarantees.definitions.pandas.core.frame.DataFrame.filter import filters_columns
from dille.guarantees.definitions.pandas.core.frame.DataFrame.reindex import (
    REINDEX_ENDPOINTS,
    get_reindexed_rows,
    get_target_index_value,
)
from dille.guarantees.definitions.pandas.core.frame.DataFrame.util import get_dataframe_axis, get_method_endpoints, get_self
from dille.guarantees.definitions.pandas.core.series.Series.util import get_series_method_endpoints
from dille.guarantees.guarantee_not_implemented_error import GuaranteeNotImplementedError

# Methods that keep every row and its index entry (they may permute rows, or change columns or values).
_INDEX_KEEPING_METHODS = (
    "copy",
    "astype",
    "convert_dtypes",
    "fillna",
    "bfill",
    "interpolate",
    "replace",
    "map",
    "applymap",
    "where",
    "select_dtypes",
    "pop",
)
_INDEX_KEEPING_ENDPOINTS = (
    *(endpoint for method in _INDEX_KEEPING_METHODS for endpoint in get_method_endpoints(method=method)),
    *get_series_method_endpoints(method="map"),
)
# Methods that keep a subset of the rows, unless they remove columns instead (`dropna(axis=1)`).
_ROW_FILTERING_ENDPOINTS = (
    *get_method_endpoints(method="dropna"),
    *get_method_endpoints(method="drop_duplicates"),
    *get_method_endpoints(method="query"),
)


@multi_guarantee(
    guarantee_id="IL-0004",
    api_endpoints=_INDEX_KEEPING_ENDPOINTS,
    applies_to=INDEX_PROPERTIES,
)
def index_keeping_method_index(context: GuaranteeCalculationContext) -> Any:
    """
    These methods keep every row with its index entry: they change values (e.g., `fillna`), dtypes, or columns (e.g.,
    `select_dtypes`, or `pop`, which returns a column of the frame).
    """
    index_property = inherit_index_property(context, data=get_self(context))
    return index_property


@multi_guarantee(
    guarantee_id="IL-0005",
    api_endpoints=get_method_endpoints(method="sort_values"),
    applies_to=INDEX_PROPERTIES,
)
def sort_values_index(context: GuaranteeCalculationContext) -> Any:
    """Sorting permutes the rows, which keeps their index, unless `ignore_index` replaces it by a default index."""
    kwargs = context.state.node_kwarg_resolver.get(context.node)
    if _ignores_index(kwargs):
        index_property = fresh_index_property(context)
        return index_property
    index_property = inherit_index_property(context, data=get_self(context))
    return index_property


@multi_guarantee(
    guarantee_id="IL-0006",
    api_endpoints=_ROW_FILTERING_ENDPOINTS,
    applies_to=INDEX_PROPERTIES,
)
def row_filtering_method_index(context: GuaranteeCalculationContext) -> Any:
    """
    `dropna`, `drop_duplicates`, and `query` keep a subset of the rows with their index entries, unless `ignore_index`
    replaces them by a default index. `dropna(axis=1)` removes columns instead, which keeps every row.
    """
    kwargs = context.state.node_kwarg_resolver.get(context.node)
    if _ignores_index(kwargs):
        index_property = fresh_index_property(context)
        return index_property
    df_self = get_self(context)
    removes_columns = kwargs.has(keyword="axis") and get_dataframe_axis(kwargs) == 1
    if removes_columns:
        index_property = inherit_index_property(context, data=df_self)
        return index_property
    index_property = subset_index_property(context, data=df_self)
    return index_property


@multi_guarantee(
    guarantee_id="IL-0007",
    api_endpoints=get_method_endpoints(method="drop"),
    applies_to=INDEX_PROPERTIES,
)
def drop_index(context: GuaranteeCalculationContext) -> Any:
    """Removing rows by index entry keeps the other rows; removing only columns keeps every row."""
    df_self = get_self(context)
    if removes_rows(context):
        index_property = subset_index_property(context, data=df_self)
        return index_property
    index_property = inherit_index_property(context, data=df_self)
    return index_property


@multi_guarantee(
    guarantee_id="IL-0008",
    api_endpoints=get_method_endpoints(method="filter"),
    applies_to=INDEX_PROPERTIES,
)
def filter_index(context: GuaranteeCalculationContext) -> Any:
    """Filtering the columns keeps every row; filtering the index keeps the rows whose index entries match."""
    df_self = get_self(context)
    if filters_columns(context):
        index_property = inherit_index_property(context, data=df_self)
        return index_property
    index_property = subset_index_property(context, data=df_self)
    return index_property


@multi_guarantee(
    guarantee_id="IL-0009",
    api_endpoints=get_method_endpoints(method="rename"),
    applies_to=INDEX_PROPERTIES,
)
def rename_index(context: GuaranteeCalculationContext) -> Any:
    """
    Renaming only the columns keeps the index. Renaming the index entries may make entries equal, so the index is
    unknown; the name of the index is kept either way.
    """
    df_self = get_self(context)
    kwargs = context.state.node_kwarg_resolver.get(context.node)
    renames_index = is_given(kwargs, keyword="index") or (
        is_given(kwargs, keyword="mapper") and get_dataframe_axis(kwargs) == 0
    )
    if renames_index and context.property_name != INDEX_NAME:
        lineage = Unknown()
        return lineage
    index_property = inherit_index_property(context, data=df_self)
    return index_property


@multi_guarantee(
    guarantee_id="IL-0010",
    api_endpoints=get_method_endpoints(method="rename_axis"),
    applies_to=INDEX_PROPERTIES,
)
def rename_axis_index(context: GuaranteeCalculationContext) -> Any:
    """
    Renaming an axis keeps the index entries. The index is renamed by `mapper` along the rows (the default axis) or by
    `index`, which may also map the old name through a dict; a function that maps it is not resolved.
    """
    df_self = get_self(context)
    if context.property_name != INDEX_NAME:
        lineage = resolve_index_lineage(context, node=df_self)
        return lineage
    kwargs = context.state.node_kwarg_resolver.get(context.node)
    if not kwargs.is_default_kwarg(keyword="index"):
        old_name = resolve_index_name(context, node=df_self)
        name = _rename(context, kwargs=kwargs, keyword="index", old_name=old_name)
        return name
    renames_index = not kwargs.is_default_kwarg(keyword="mapper") and get_dataframe_axis(kwargs) == 0
    if not renames_index:
        name = resolve_index_name(context, node=df_self)
        return name
    name = resolve_static_value(context.state.data_tracer, node=kwargs.get_node(keyword="mapper"))
    if not isinstance(name, Hashable):
        raise GuaranteeNotImplementedError("Only a scalar mapper renames the index")
    return name


@multi_guarantee(
    guarantee_id="IL-0011",
    api_endpoints=get_method_endpoints(method="sample"),
    applies_to=INDEX_PROPERTIES,
)
def sample_index(context: GuaranteeCalculationContext) -> Any:
    """
    Sampling columns (`axis=1`) keeps every row. Sampling rows without replacement keeps a subset of them, whereas
    sampling with replacement can repeat rows and their index entries, which makes the index unknown. `index_lineage`
    is structural, like `row_count`, so the sampling design decision (propagating statistics as if nothing was sampled)
    does not apply to it. `ignore_index` replaces the index by a default index.
    """
    df_self = get_self(context)
    kwargs = context.state.node_kwarg_resolver.get(context.node)
    if get_dataframe_axis(kwargs) == 1:
        index_property = inherit_index_property(context, data=df_self)
        return index_property
    if _ignores_index(kwargs):
        index_property = fresh_index_property(context)
        return index_property
    if context.property_name == INDEX_NAME:
        name = resolve_index_name(context, node=df_self)
        return name
    replaces = kwargs.get_const(keyword="replace")
    if replaces is not False:
        lineage = Unknown()
        return lineage
    index_property = subset_index_property(context, data=df_self)
    return index_property


@multi_guarantee(
    guarantee_id="IL-0012",
    api_endpoints=get_method_endpoints(method="set_index"),
    applies_to=INDEX_PROPERTIES,
)
def set_index_index(context: GuaranteeCalculationContext) -> Any:
    """
    A single key column becomes the index, which is named after it. It is a tracked index of its own if its values are
    provably unique and complete (see `is_unique_column`). Several keys (or `append=True`) give a MultiIndex, whose joint
    uniqueness is not known, and keys that are arrays are not resolved; such an index is unknown.
    """
    df_self = get_self(context)
    kwargs = context.state.node_kwarg_resolver.get(context.node)
    key = get_set_index_key(context, node=context.node)
    appends = kwargs.get_const(keyword="append") is not False
    if key is None or appends:
        if context.property_name == INDEX_NAME:
            raise GuaranteeNotImplementedError("The names of a MultiIndex, or of an index set from an array, are not resolved")
        lineage = Unknown()
        return lineage
    if context.property_name == INDEX_NAME:
        return key
    is_unique = is_unique_column(
        lambda property_name, column: context.state.property_resolver.get_property(
            node=df_self, property=property_name, column_name=column
        ),
        column=key,
    )
    lineage = SameAs(origin=get_origin(context)) if is_unique else Unknown()
    return lineage


@multi_guarantee(
    guarantee_id="IL-0013",
    api_endpoints=get_method_endpoints(method="reset_index"),
    applies_to=INDEX_PROPERTIES,
)
def reset_index_index(context: GuaranteeCalculationContext) -> Any:
    """
    The index is replaced by a default index, whether the old one is dropped or inserted as a column. Resetting only
    some `level`s of a MultiIndex keeps the other levels, which is not resolved.
    """
    kwargs = context.state.node_kwarg_resolver.get(context.node)
    if is_given(kwargs, keyword="level"):
        raise GuaranteeNotImplementedError("Resetting some levels of a MultiIndex is not resolved")
    index_property = fresh_index_property(context)
    return index_property


@multi_guarantee(
    guarantee_id="IL-0030",
    api_endpoints=REINDEX_ENDPOINTS,
    applies_to=INDEX_PROPERTIES,
)
def reindex_index(context: GuaranteeCalculationContext) -> Any:
    """
    Reindexing the columns keeps the index. Reindexing the rows gives exactly the given index: that of a traced frame
    (`X.index`, including its name), or a literal list (which keeps the name of the frame's index).
    """
    df_self = get_self(context)
    target_index = get_target_index_value(context)
    if target_index is None:
        index_property = inherit_index_property(context, data=df_self)
        return index_property
    if context.property_name == INDEX_NAME and is_index_attribute(target_index):
        name = resolve_index_name(context, node=target_index.expr)
        return name
    if context.property_name == INDEX_NAME:
        name = resolve_index_name(context, node=df_self)
        return name
    reindexed_rows = get_reindexed_rows(context)
    lineage = reindexed_rows.lineage
    return lineage


def _ignores_index(kwargs: EnrichedKwargs) -> bool:
    """Tests whether `ignore_index` replaces the index of the result by a default index."""
    if not kwargs.has(keyword="ignore_index") or kwargs.is_default_kwarg(keyword="ignore_index"):
        # The methods that accept it keep the index by default.
        return False
    ignores_index = kwargs.get_const(keyword="ignore_index") is True
    return ignores_index


def get_set_index_key(context: GuaranteeCalculationContext, *, node: nodes.Call) -> Hashable | None:
    """Resolves the column label of the only key of a `set_index` call, or `None` for several keys or an array key."""
    kwargs = context.state.node_kwarg_resolver.get(node)
    keys = kwargs.get_value(keyword="keys")
    key_nodes = keys.elts if isinstance(keys, nodes.List | nodes.Tuple) else [keys]
    if len(key_nodes) != 1:
        # Several keys make a MultiIndex.
        return None
    key_node = key_nodes[0]
    if isinstance(key_node, nodes.Name):
        key_node = context.state.data_tracer.resolve_to_assigned_value_node(key_node)
    if not isinstance(key_node, nodes.Const):
        # An array or Series sets the index without being a column of the frame.
        return None
    key = key_node.value
    return key


def _rename(context: GuaranteeCalculationContext, *, kwargs: EnrichedKwargs, keyword: str, old_name: Hashable) -> Hashable:
    """Applies the `index` argument of `rename_axis` to the old name: a new name, or a dict that maps the old name."""
    value = resolve_static_value(context.state.data_tracer, node=kwargs.get_node(keyword=keyword))
    if isinstance(value, dict):
        name = value.get(old_name, old_name)
        return name
    if not isinstance(value, Hashable):
        raise GuaranteeNotImplementedError(f"rename_axis({keyword}=...) is not resolved")
    return value
