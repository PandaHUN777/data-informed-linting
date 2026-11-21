"""
Guarantees of `DataFrame.reset_index`, which replaces the index by a default one. Unless `drop=True`, the old index is
inserted as the first column: `index`, or `level_0` if a column `index` exists. The index is not tracked, so the values
of that column (and the name of a named index) are not known yet; they require the `index_lineage` property.
"""

from typing import Any

import astroid.nodes as nodes

from dille.astroid_tools.kwargs.util import is_given
from dille.astroid_tools.types import AstroidName
from dille.guarantees.calculator import GuaranteeCalculationContext
from dille.guarantees.calculators.basics import inherit_property
from dille.guarantees.decorators import multi_guarantee, multi_non_derivable_guarantee
from dille.guarantees.definitions.pandas.core.frame.DataFrame.util import DATAFRAME_ENDPOINTS, get_method_endpoints, get_self
from dille.guarantees.guarantee_not_implemented_error import GuaranteeNotImplementedError
from dille.guarantees.util import select_target_columns

_RESET_INDEX_ENDPOINTS = get_method_endpoints(method="reset_index")
_DEFAULT_INDEX_NAME = "index"
_FALLBACK_INDEX_NAME = "level_0"
# Calls whose result has a named index (or a MultiIndex), which `reset_index` inserts under that name.
_INDEX_NAMING_METHODS = (
    "set_index",
    "rename_axis",
    "set_axis",
    "value_counts",
    "groupby",
    "pivot",
    "pivot_table",
    "stack",
    "unstack",
    "crosstab",
    "resample",
)
# DataFrame methods that keep the index of `self`, so its name is determined by how `self` was created.
_INDEX_PRESERVING_METHODS = (
    "drop",
    "dropna",
    "fillna",
    "bfill",
    "ffill",
    "replace",
    "astype",
    "convert_dtypes",
    "sort_values",
    "sort_index",
    "rename",
    "drop_duplicates",
    "copy",
    "sample",
    "filter",
    "select_dtypes",
    "query",
    "interpolate",
    "where",
    "map",
    "applymap",
    "head",
    "tail",
    "assign",
    "round",
    "clip",
    "abs",
)
_ROOT_READERS = ("pandas.read_csv", "pandas.read_excel")
# Bounds the walk back through the lineage of `self`.
_MAX_LINEAGE_STEPS = 100


@multi_guarantee(
    guarantee_id="DF-0026",
    api_endpoints=_RESET_INDEX_ENDPOINTS,
    applies_to=("columns", "column_count", "row_count", "shape"),
)
def dataframe_reset_index_structure(context: GuaranteeCalculationContext) -> Any:
    """Every row is kept. Unless `drop=True`, the old index is inserted as the first column."""
    df_self = get_self(context)
    inserted_column = _get_inserted_column(context, df_self=df_self)
    self_columns = context.state.property_resolver.get_property(node=df_self, property="columns")
    columns = list(self_columns)
    if inserted_column is not None:
        columns.insert(0, inserted_column)
    if context.property_name == "columns":
        target_columns = select_target_columns(context, columns)
        return target_columns
    if context.property_name == "column_count":
        column_count = len(columns)
        return column_count
    if inserted_column is not None and context.target_column == inserted_column:
        # The inserted column has a value for every row.
        prop = _get_inserted_column_shape(context, df_self=df_self)
        return prop
    if context.property_name == "shape" and context.target_column is None:
        row_count = context.state.property_resolver.get_property(node=df_self, property="row_count")
        shape = (row_count, len(columns))
        return shape
    prop = inherit_property(context, data_parameter="self")
    return prop


@multi_guarantee(
    guarantee_id="DF-0027",
    api_endpoints=_RESET_INDEX_ENDPOINTS,
    applies_to=("nunique", "value_counts", "hasna"),
)
def dataframe_reset_index_column_statistics(context: GuaranteeCalculationContext) -> Any:
    """
    The existing columns are unchanged. The inserted index column has no missing values, but its values depend on how
    the index relates to other frames, which is not tracked yet.
    """
    df_self = get_self(context)
    inserted_column = _get_inserted_column(context, df_self=df_self)
    is_inserted_column = inserted_column is not None and context.target_column == inserted_column
    if not is_inserted_column:
        prop = inherit_property(context, data_parameter="self")
        return prop
    if context.property_name == "hasna":
        # An index has a label for every row.
        return False
    raise GuaranteeNotImplementedError("The values of the inserted index column require the index_lineage property")


@multi_guarantee(
    guarantee_id="DF-0028",
    api_endpoints=_RESET_INDEX_ENDPOINTS,
    applies_to=("spearman",),
    precondition=lambda context: _drops_index(context),
)
def dataframe_reset_index_dropped_correlation(context: GuaranteeCalculationContext) -> Any:
    """With `drop=True`, the columns and rows are unchanged, so the correlations are too."""
    return inherit_property(context, data_parameter="self")


@multi_non_derivable_guarantee(
    guarantee_id="DF-0029",
    api_endpoints=_RESET_INDEX_ENDPOINTS,
    applies_to=("spearman",),
    precondition=lambda context: not _drops_index(context),
    reason="The correlation with the inserted index column depends on the row order",
)
def dataframe_reset_index_inserted_correlation() -> None:
    """Every column's correlations include the inserted index column."""


def _drops_index(context: GuaranteeCalculationContext) -> bool:
    kwargs = context.state.node_kwarg_resolver.get(context.node)
    drop = kwargs.get_const(keyword="drop")
    drops_index = drop is True
    return drops_index


def _get_inserted_column(context: GuaranteeCalculationContext, *, df_self: nodes.NodeNG) -> Any:
    """Returns the label of the column that holds the old index, or `None` when `drop=True`."""
    kwargs = context.state.node_kwarg_resolver.get(context.node)
    has_level = is_given(kwargs, keyword="level")
    if has_level:
        raise GuaranteeNotImplementedError("reset_index guarantees do not support `level`")
    if _drops_index(context):
        # The old index is discarded.
        return None
    self_columns = context.state.property_resolver.get_property(node=df_self, property="columns")
    columns = list(self_columns)
    has_names = is_given(kwargs, keyword="names")
    if has_names:
        names = kwargs.get_const(keyword="names")
        if not isinstance(names, str):
            raise GuaranteeNotImplementedError(f"reset_index guarantees require a single string `names`, received {names!r}")
        inserted_column = names
    else:
        has_named_index = _has_named_index(context, data=df_self)
        if has_named_index:
            raise GuaranteeNotImplementedError("The name of a named index requires the index_lineage property")
        inserted_column = _DEFAULT_INDEX_NAME if _DEFAULT_INDEX_NAME not in columns else _FALLBACK_INDEX_NAME
    allows_duplicates = kwargs.get_const(keyword="allow_duplicates") is True
    if inserted_column in columns and not allows_duplicates:
        raise ValueError(f"cannot insert {inserted_column}, already exists")
    return inserted_column


def _get_inserted_column_shape(context: GuaranteeCalculationContext, *, df_self: nodes.NodeNG) -> Any:
    row_count = context.state.property_resolver.get_property(node=df_self, property="row_count")
    if context.property_name == "row_count":
        return row_count
    # Mirrors the `shape` shadow property, which reports the shape of the requested column.
    shape = (row_count,)
    return shape


def _has_named_index(context: GuaranteeCalculationContext, *, data: nodes.NodeNG) -> bool:
    """
    Tests whether `data` may have a named index, by walking back through index-preserving DataFrame methods to the call
    that created it (e.g., `set_index`, `groupby`, or `read_csv` with `index_col`). The index is not tracked, so the
    default unnamed index is assumed for every other origin (e.g., `read_csv`, `merge`, or a scikit-learn result).
    """
    node = data
    for _ in range(_MAX_LINEAGE_STEPS):
        if isinstance(node, AstroidName):
            node = context.state.data_tracer.resolve_to_assigned_value_node(node)
        if isinstance(node, nodes.Subscript):
            # Selecting columns keeps the index.
            node = node.value
            continue
        if not isinstance(node, nodes.Call):
            # Literals and other values have a default index.
            return False
        endpoint = context.state.call_name_resolver.resolve(node)
        if not isinstance(endpoint, str):
            # Unresolved calls are assumed to create a default index.
            return False
        parts = endpoint.split(".")
        names_index = any(part in _INDEX_NAMING_METHODS for part in parts)
        if names_index:
            # The index was named by one of these calls (or is a MultiIndex).
            return True
        kwargs = context.state.node_kwarg_resolver.get(node)
        if endpoint in _ROOT_READERS:
            reads_index = is_given(kwargs, keyword="index_col")
            return reads_index
        if endpoint in DATAFRAME_ENDPOINTS:
            has_index = is_given(kwargs, keyword="index")
            return has_index
        owner = ".".join(parts[:-1])
        method = parts[-1]
        is_preserving_method = owner in DATAFRAME_ENDPOINTS and method in _INDEX_PRESERVING_METHODS
        if not is_preserving_method:
            # Other origins (including `reset_index` itself) are assumed to create a default index.
            return False
        node = kwargs.get_node(keyword="self")
    raise GuaranteeNotImplementedError("The origin of the index could not be determined")
