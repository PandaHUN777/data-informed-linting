"""
Guarantees of `DataFrame.reset_index`, which replaces the index by a default one.

- With `drop=True`, the old index is discarded, so every column, row, and value is unchanged.
- With `drop=False` (the default), the old index is inserted as the first column. It is named after `names` if given,
  after the index if that is named (the `index_name` property), and `index` otherwise (or `level_0` if a column is
  already named `index`). Its values are the old index entries, whose statistics follow from the `index_lineage` property (see
  `_calculate_index_statistic`). The other columns are unchanged, but their correlations include the inserted column,
  whose correlations depend on the order of the rows, so `spearman` is not derivable.
"""

from collections.abc import Hashable
from typing import Any

import astroid.nodes as nodes

from dille.astroid_tools.kwargs.util import argument_equals, is_given
from dille.astroid_tools.static_values import resolve_static_value
from dille.guarantees.calculator import GuaranteeCalculationContext
from dille.guarantees.calculators.basics import inherit_property
from dille.guarantees.calculators.index_lineage import (
    INDEX_PROPERTIES,
    IndexOrigin,
    Range,
    SameAs,
    TrackedIndex,
    resolve_index_lineage,
    resolve_index_name,
)
from dille.guarantees.calculators.index_lineage_helpers import fresh_index_property
from dille.guarantees.decorators import multi_guarantee, multi_non_derivable_guarantee
from dille.guarantees.definitions.pandas.core.frame.DataFrame.set_index import get_set_index_key
from dille.guarantees.definitions.pandas.core.frame.DataFrame.util import DATAFRAME_ENDPOINTS, get_method_endpoints, get_self
from dille.guarantees.definitions.pandas.core.index_util import get_literal_index_entries
from dille.guarantees.definitions.pandas.core.series.Series.util import SERIES_ENDPOINTS
from dille.guarantees.guarantee_not_implemented_error import GuaranteeNotImplementedError
from dille.guarantees.non_derivable_guarantee import GuaranteeNotDerivableError
from dille.guarantees.util import get_value_counts_dict, select_target_columns

_RESET_INDEX_ENDPOINTS = get_method_endpoints(method="reset_index")
# The calls that create a tracked index whose entries `_get_index_value_counts` traces back.
_SET_INDEX_ENDPOINTS = get_method_endpoints(method="set_index")
_CONSTRUCTOR_ENDPOINTS = (*DATAFRAME_ENDPOINTS, *SERIES_ENDPOINTS)
_DEFAULT_NAME = "index"
_FALLBACK_NAME = "level_0"
_UNSUPPORTED_OPTIONS = ("level", "col_level", "col_fill", "allow_duplicates")
_STRUCTURE_PROPERTIES = ("columns", "column_count", "row_count", "shape")
_COLUMN_STATISTICS = ("nunique", "value_counts", "hasna", "dtype")


@multi_guarantee(
    guarantee_id="DF-0026",
    api_endpoints=_RESET_INDEX_ENDPOINTS,
    applies_to=(*_STRUCTURE_PROPERTIES, *_COLUMN_STATISTICS, "spearman"),
    precondition=lambda context: _drops_index(context),
)
def dataframe_reset_index_drop(context: GuaranteeCalculationContext) -> Any:
    """With `drop=True`, the old index is discarded, so every column, row, value, and correlation is unchanged."""
    prop = inherit_property(context, data_parameter="self")
    return prop


@multi_guarantee(
    guarantee_id="DF-0100",
    api_endpoints=_RESET_INDEX_ENDPOINTS,
    applies_to=_STRUCTURE_PROPERTIES,
    precondition=lambda context: not _drops_index(context),
)
def dataframe_reset_index_structure(context: GuaranteeCalculationContext) -> Any:
    """Inserting the old index as the first column adds one column and keeps every row."""
    _check_options(context)
    df_self = get_self(context)
    columns = _get_result_columns(context)
    if context.property_name == "columns":
        target_columns = select_target_columns(context, columns)
        return target_columns
    if context.property_name == "column_count":
        column_count = len(columns)
        return column_count
    row_count = context.state.property_resolver.get_property(node=df_self, property="row_count")
    if context.property_name == "row_count":
        return row_count
    shape = (row_count, len(columns)) if context.target_column is None else (row_count,)
    return shape


@multi_guarantee(
    guarantee_id="DF-0101",
    api_endpoints=_RESET_INDEX_ENDPOINTS,
    applies_to=_COLUMN_STATISTICS,
    precondition=lambda context: not _drops_index(context),
)
def dataframe_reset_index_column_statistics(context: GuaranteeCalculationContext) -> Any:
    """
    The inserted column holds the entries of the old index, whose statistics follow from its `index_lineage` (see
    `_calculate_index_statistic`). The other columns are unchanged.
    """
    _check_options(context)
    df_self = get_self(context)
    inserted_column, *self_columns = _get_result_columns(context)
    if context.target_column == inserted_column:
        prop = _calculate_index_statistic(context, frame=df_self)
        return prop
    if context.target_column not in self_columns:
        raise KeyError(f"Column {context.target_column!r} is not part of the result")
    prop = context.state.property_resolver.get_property(
        node=df_self, property=context.property_name, column_name=context.target_column
    )
    return prop


@multi_non_derivable_guarantee(
    guarantee_id="DF-0102",
    api_endpoints=_RESET_INDEX_ENDPOINTS,
    applies_to=("spearman",),
    precondition=lambda context: not _drops_index(context),
    reason="The correlations with the inserted index column depend on the order of the rows",
)
def dataframe_reset_index_spearman() -> None:
    """The inserted column numbers the rows (or holds the entries of another index), which pairs with their order."""


@multi_guarantee(
    guarantee_id="DF-0098",
    api_endpoints=_RESET_INDEX_ENDPOINTS,
    applies_to=INDEX_PROPERTIES,
)
def dataframe_reset_index_index(context: GuaranteeCalculationContext) -> Any:
    """
    The index is replaced by a default index, whether the old one is dropped or inserted as a column. Resetting only
    some `level`s of a MultiIndex keeps the other levels, which is not resolved.
    """
    kwargs = context.state.node_kwarg_resolver.get(context.node)
    if is_given(kwargs, keyword="level"):
        raise GuaranteeNotImplementedError("Resetting some levels of a MultiIndex is not resolved")
    index_property = fresh_index_property(context)
    return index_property


def _drops_index(context: GuaranteeCalculationContext) -> bool:
    kwargs = context.state.node_kwarg_resolver.get(context.node)
    drops_index = argument_equals(kwargs, keyword="drop", expected=True)
    return drops_index


def _check_options(context: GuaranteeCalculationContext) -> None:
    kwargs = context.state.node_kwarg_resolver.get(context.node)
    for option in _UNSUPPORTED_OPTIONS:
        if kwargs.has(keyword=option) and not kwargs.is_default_kwarg(keyword=option):
            raise GuaranteeNotImplementedError(f"reset_index guarantees do not support `{option}`")


def _get_result_columns(context: GuaranteeCalculationContext) -> list[Hashable]:
    """Returns the columns of the result: the inserted column of the old index, then the columns of the frame."""
    self_columns = list(context.state.property_resolver.get_property(node=get_self(context), property="columns"))
    inserted_column = _get_inserted_column(context, columns=self_columns)
    columns = [inserted_column, *self_columns]
    return columns


def _get_inserted_column(context: GuaranteeCalculationContext, *, columns: list[Any]) -> Hashable:
    """Names the column of the old index like pandas does, which raises if a column of that name already exists."""
    kwargs = context.state.node_kwarg_resolver.get(context.node)
    if is_given(kwargs, keyword="names"):
        names = resolve_static_value(context.state.data_tracer, node=kwargs.get_node(keyword="names"))
        name = _get_single_name(names)
    else:
        name = resolve_index_name(context, node=get_self(context))
    if name is None:
        name = _DEFAULT_NAME if _DEFAULT_NAME not in columns else _FALLBACK_NAME
    if name in columns:
        raise ValueError(f"cannot insert {name}, already exists")
    return name


def _get_single_name(names: Any) -> Hashable:
    if not isinstance(names, list | tuple):
        return names
    if len(names) != 1:
        raise GuaranteeNotImplementedError("Several names are only valid for a MultiIndex, which is not supported")
    name = names[0]
    return name


def _calculate_index_statistic(context: GuaranteeCalculationContext, *, frame: nodes.NodeNG) -> Any:
    """
    Calculates `nunique`, `value_counts`, `hasna`, or `dtype` of the entries of the index of `frame`, which follow from
    its `index_lineage`. The entries of a tracked index are unique and never missing, so `nunique` is its number of rows
    and `hasna` is `False`. The values of the entries of an index that is created elsewhere are traced back to the call
    that created it (see `_get_index_value_counts`); those of an unknown subset of an index are not derivable.
    """
    lineage = resolve_index_lineage(context, node=frame)
    property_name = context.property_name
    if property_name == "dtype" and isinstance(lineage, Range):
        # A default index holds 64-bit integers.
        return "int64"
    if property_name == "dtype":
        raise GuaranteeNotImplementedError("The dtype of an index other than a default index is not resolved")
    if not isinstance(lineage, TrackedIndex):
        raise GuaranteeNotDerivableError(context, reason="The index is not tracked, so its entries may repeat or be missing")
    if property_name == "hasna":
        # A tracked index has no missing entries.
        return False
    if property_name == "nunique" and isinstance(lineage, Range):
        nunique = lineage.length
        return nunique
    if property_name == "nunique":
        # The entries of a tracked index are unique.
        nunique = context.state.property_resolver.get_property(node=frame, property="row_count", prop_type=int)
        return nunique
    if isinstance(lineage, Range):
        value_counts = {entry: 1 for entry in range(lineage.length)}
        return value_counts
    if isinstance(lineage, SameAs):
        value_counts = _get_index_value_counts(context, origin=lineage.origin)
        return value_counts
    raise GuaranteeNotDerivableError(context, reason="The index is an unknown subset of another index")


def _get_index_value_counts(context: GuaranteeCalculationContext, *, origin: IndexOrigin) -> dict[Hashable, int]:
    """
    Resolves the `value_counts` of the entries of the index that the call at `origin` created: the values of the key
    column that `set_index` made the index, or the literal index of a constructor. `SameAs` does not
    record the entries, so they are traced back to that call. Every entry occurs once.
    """
    node = origin.node
    if not isinstance(node, nodes.Call):
        raise GuaranteeNotImplementedError("The index of a subscript is not traced back")
    endpoint = context.state.call_name_resolver.resolve(node)
    if endpoint in _SET_INDEX_ENDPOINTS:
        key = get_set_index_key(context, node=node)
        kwargs = context.state.node_kwarg_resolver.get(node)
        frame = kwargs.get(keyword="self", obj_type=nodes.NodeNG)
        entry_counts = get_value_counts_dict(context, node=frame, column=key)
        return entry_counts
    if endpoint in _CONSTRUCTOR_ENDPOINTS:
        entries = get_literal_index_entries(context, node=node)
        if entries is None:
            raise GuaranteeNotImplementedError("The index of this constructor is not literal")
        entry_counts = {entry: 1 for entry in entries}
        return entry_counts
    raise GuaranteeNotImplementedError(f"The index created by {endpoint} is not traced back")
