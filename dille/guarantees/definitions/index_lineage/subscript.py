"""
Guarantees of the `index_lineage` and `index_name` of subscripts, which select columns (`df["a"]`, `df[["a", "b"]]`)
or rows (`df[mask]`, `df[1:5]`, `df.loc[mask]`, `df.iloc[:10]`).
"""

from enum import Enum, auto
from typing import Any

import astroid.nodes as nodes

from dille.guarantees.calculator import GuaranteeCalculationContext
from dille.guarantees.calculators.index_lineage import (
    INDEX_NAME,
    INDEX_PROPERTIES,
    Unknown,
    inherit_index_property,
    is_mask_or_slice,
    subset_index_property,
)
from dille.guarantees.decorators import guarantee
from dille.guarantees.guarantee_not_implemented_error import GuaranteeNotImplementedError

_SUBSCRIPT_ENDPOINT = "dille.guarantees.subscript"
_LOC_INDEXER = "loc"
_ILOC_INDEXER = "iloc"


class _Selection(Enum):
    """What a subscript selects, as far as it affects the index."""

    # Every row, with its index entry (e.g., a column selection).
    ALL_ROWS = auto()
    # A subset of the rows, with their index entries.
    SOME_ROWS = auto()
    # Rows that may repeat (e.g., a list of index entries with duplicates), or a single row (indexed by the columns).
    UNKNOWN = auto()


@guarantee(
    guarantee_id="IL-0014",
    api_endpoint=_SUBSCRIPT_ENDPOINT,
    applies_to=INDEX_PROPERTIES,
)
def subscript_index(context: GuaranteeCalculationContext) -> Any:
    """
    Selecting columns keeps every row; selecting rows by a boolean mask, a slice, or distinct index entries or positions keeps a
    subset of them. For a DataFrame, any other key selects either columns or rows by a mask, which both keep a subset.
    The name of the index is kept, unless a single row is selected.
    """
    kwargs = context.state.node_kwarg_resolver.get(context.node)
    frame = kwargs.get(keyword="self", obj_type=nodes.NodeNG)
    key = kwargs.get_node(keyword="slice")
    is_indexer = isinstance(frame, nodes.Attribute) and frame.attrname in (_LOC_INDEXER, _ILOC_INDEXER)
    if is_indexer:
        selection = _get_indexer_selection(context, indexer=frame.attrname, key=key)
        frame = frame.expr
    else:
        selection = _get_subscript_selection(context, frame=frame, key=key)
    match selection:
        case _Selection.ALL_ROWS:
            index_property = inherit_index_property(context, data=frame)
        case _Selection.SOME_ROWS:
            index_property = subset_index_property(context, data=frame)
        case _:
            if context.property_name == INDEX_NAME:
                raise GuaranteeNotImplementedError("The index of a selection that may repeat rows is not resolved")
            index_property = Unknown()
    return index_property


def _get_subscript_selection(context: GuaranteeCalculationContext, *, frame: nodes.NodeNG, key: nodes.NodeNG) -> _Selection:
    """
    `df[key]` selects columns by label, or rows by a boolean mask or a slice. For a Series, it selects rows by index
    entry, which a list of entries may repeat.
    """
    value = _resolve_name(context, node=key)
    if isinstance(value, nodes.Const):
        # A column of a DataFrame, or a single value of a Series (whose index is irrelevant).
        return _Selection.ALL_ROWS
    if is_mask_or_slice(context, node=key):
        # A boolean mask or a slice selects rows.
        return _Selection.SOME_ROWS
    if isinstance(value, nodes.List | nodes.Tuple):
        selection = _get_list_selection(context, frame=frame, elements=value.elts)
        return selection
    if _is_dataframe(context, frame=frame):
        # A DataFrame key selects columns, or rows by a mask, so the index is a subset either way.
        return _Selection.SOME_ROWS
    # A Series may select repeated index entries.
    return _Selection.UNKNOWN


def _get_list_selection(
    context: GuaranteeCalculationContext, *, frame: nodes.NodeNG, elements: list[nodes.NodeNG]
) -> _Selection:
    """A list of column labels selects columns; distinct index entries (of a Series) select a subset of its rows."""
    values = [_resolve_name(context, node=element) for element in elements]
    if not all(isinstance(value, nodes.Const) for value in values):
        # Computed keys are not resolved.
        return _Selection.UNKNOWN
    keys = [value.value for value in values]
    if all(isinstance(key, bool) for key in keys):
        # A boolean list is a mask of the rows.
        return _Selection.SOME_ROWS
    try:
        columns = list(context.state.property_resolver.get_property(node=frame, property="columns"))
    except Exception:
        columns = list()
    if len(keys) > 0 and all(key in columns for key in keys):
        # Column labels select columns.
        return _Selection.ALL_ROWS
    if len(set(keys)) == len(keys):
        # Distinct index entries select distinct rows (pandas raises for absent ones), or columns that were not resolved.
        return _Selection.SOME_ROWS
    # Repeated index entries repeat rows.
    return _Selection.UNKNOWN


def _get_indexer_selection(context: GuaranteeCalculationContext, *, indexer: str, key: nodes.NodeNG) -> _Selection:
    """
    `df.loc[rows, columns]` and `df.iloc[rows, columns]` select rows by the first key: every row for `:`, a subset for a
    mask, a slice, or distinct index entries (positions). A single entry (position) selects one row, which is a Series indexed
    by the columns.
    """
    row_key = key.elts[0] if isinstance(key, nodes.Tuple) else key
    is_full_slice = (
        isinstance(row_key, nodes.Slice) and row_key.lower is None and row_key.upper is None and row_key.step is None
    )
    if is_full_slice:
        # `:` selects every row.
        return _Selection.ALL_ROWS
    is_mask = is_mask_or_slice(context, node=row_key)
    if is_mask and (indexer == _LOC_INDEXER or isinstance(_resolve_name(context, node=row_key), nodes.Slice)):
        # `iloc` does not accept a boolean Series, so only its slices are recognized.
        return _Selection.SOME_ROWS
    value = _resolve_name(context, node=row_key)
    if not isinstance(value, nodes.List | nodes.Tuple):
        # A single row, or a computed key.
        return _Selection.UNKNOWN
    values = [_resolve_name(context, node=element) for element in value.elts]
    if not all(isinstance(element, nodes.Const) for element in values):
        # Computed index entries (positions) are not resolved.
        return _Selection.UNKNOWN
    keys = [element.value for element in values]
    is_distinct = len(set(keys)) == len(keys)
    selection = _Selection.SOME_ROWS if is_distinct else _Selection.UNKNOWN
    return selection


def _is_dataframe(context: GuaranteeCalculationContext, *, frame: nodes.NodeNG) -> bool:
    """A frame with several columns is a DataFrame; Dille models a Series as a frame with a single column."""
    try:
        column_count = context.state.property_resolver.get_property(node=frame, property="column_count")
    except Exception:
        # A frame whose columns are unknown may be a Series.
        return False
    is_dataframe = isinstance(column_count, int) and column_count > 1
    return is_dataframe


def _resolve_name(context: GuaranteeCalculationContext, *, node: nodes.NodeNG) -> nodes.NodeNG:
    if not isinstance(node, nodes.Name):
        return node
    try:
        value = context.state.data_tracer.resolve_to_assigned_value_node(node)
    except Exception:
        # An unresolved name is kept, so it is not recognized as a literal.
        return node
    if not isinstance(value, nodes.NodeNG):
        return node
    return value
