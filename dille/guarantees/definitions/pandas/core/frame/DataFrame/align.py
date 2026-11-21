"""
Guarantees of `DataFrame.align`, which conforms two frames to the same labels and returns both: `(left, right)`. It
joins (`join`, by default `outer`) the column labels with `axis=1`, the row labels with `axis=0`, and both by default
(`axis=None`).

- Aligning the columns keeps every row, keeps the columns that remain, and adds all-NaN columns.
- Aligning the rows depends on how the row labels of both frames relate (see `index_lineage`). Each result only holds
  the columns of its own frame, so its correlations are kept as long as it keeps every row: added rows are missing
  values, which correlations disregard.
"""

from collections.abc import Hashable
from typing import Any

import astroid.nodes as nodes
import pandas

from dille.astroid_tools.kwargs.enriched_kwargs import EnrichedKwargs
from dille.astroid_tools.kwargs.util import is_given
from dille.guarantees.calculator import GuaranteeCalculationContext
from dille.guarantees.calculators.index_lineage import (
    AlignedRows,
    Alignment,
    align_label_sets,
    calculate_aligned_column_property,
    get_origin,
    resolve_label_set,
)
from dille.guarantees.calculators.subscript import is_series_subscript
from dille.guarantees.decorators import multi_guarantee
from dille.guarantees.definitions.pandas.core.frame.DataFrame.util import get_method_endpoints, get_self
from dille.guarantees.guarantee_not_implemented_error import GuaranteeNotImplementedError
from dille.guarantees.non_derivable_guarantee import GuaranteeNotDerivableError
from dille.guarantees.util import select_target_columns

ALIGN_ENDPOINTS = get_method_endpoints(method="align")
_JOINS = ("outer", "inner", "left", "right")
_AXES = dict([(0, 0), ("index", 0), ("rows", 0), (1, 1), ("columns", 1)])
_UNSUPPORTED_OPTIONS = ("level", "method", "limit", "fill_axis", "broadcast_axis")
_SAME_ROWS = AlignedRows(keeps_every_row=True, keeps_only_rows=True, adds_rows=False)


@multi_guarantee(
    guarantee_id="DF-0075",
    api_endpoints=ALIGN_ENDPOINTS,
    applies_to=("columns", "column_count"),
)
def dataframe_align_columns(context: GuaranteeCalculationContext) -> Any:
    """Aligning the columns joins the column labels of both frames; otherwise, each result keeps its own columns."""
    columns = get_aligned_columns(context)
    if context.property_name == "column_count":
        column_count = len(columns)
        return column_count
    target_columns = select_target_columns(context, columns)
    return target_columns


@multi_guarantee(
    guarantee_id="DF-0076",
    api_endpoints=ALIGN_ENDPOINTS,
    applies_to=("row_count", "shape", "nunique", "value_counts", "hasna", "spearman"),
)
def dataframe_align_rows(context: GuaranteeCalculationContext) -> Any:
    """
    The rows follow from how the row labels of both frames relate when they are aligned, and are kept otherwise. Kept
    columns keep their statistics if their rows are unchanged; if rows are only added, their values and correlations are
    kept, and the added rows are missing values. Added columns are all-NaN.
    """
    rows, row_count = get_aligned_rows(context)
    columns = get_aligned_columns(context)
    if context.property_name in ("row_count", "shape"):
        if row_count is None:
            raise GuaranteeNotDerivableError(context, reason="The row labels of the frames are not known to be related")
        shape_or_row_count = row_count if context.property_name == "row_count" else (row_count, len(columns))
        return shape_or_row_count
    if context.target_column not in columns:
        raise KeyError(f"Column {context.target_column!r} is not part of the aligned result")
    _check_fill_value(context)
    source, _ = _get_output_frames(context)
    source_columns = list(context.state.property_resolver.get_property(node=source, property="columns"))
    if context.target_column not in source_columns:
        prop = _calculate_added_column_property(context, columns=columns, row_count=row_count)
        return prop
    if context.property_name != "spearman":
        prop = calculate_aligned_column_property(context, data=source, column=context.target_column, rows=rows)
        return prop
    if not rows.keeps_every_row:
        raise GuaranteeNotDerivableError(context, reason="Which rows of the frame remain is not known")
    correlations = context.state.property_resolver.get_property(
        node=source, property="spearman", column_name=context.target_column
    )
    # Added columns are all-NaN, so their correlations are undefined.
    aligned_correlations = {column: correlations.get(column, float("nan")) for column in columns}
    return aligned_correlations


def get_aligned_columns(context: GuaranteeCalculationContext) -> list[Hashable]:
    """
    Calculates the columns of the requested result. Aligning the columns joins the column labels like pandas joins
    them, which is resolved by aligning empty frames with the same columns.
    """
    kwargs = context.state.node_kwarg_resolver.get(context.node)
    _check_options(kwargs)
    source, other = _get_output_frames(context)
    source_columns = list(context.state.property_resolver.get_property(node=source, property="columns"))
    axis = get_align_axis(kwargs)
    if axis == 0:
        return source_columns
    frames = (get_self(context), _get_other(context))
    if any(is_series_subscript(context, node=frame) for frame in frames):
        raise GuaranteeNotImplementedError("Aligning the columns of a frame with a Series is not supported")
    left_columns, right_columns = [
        list(context.state.property_resolver.get_property(node=frame, property="columns")) for frame in frames
    ]
    empty_left, empty_right = pandas.DataFrame(columns=left_columns).align(
        pandas.DataFrame(columns=right_columns), join=get_align_join(kwargs), axis=1
    )
    aligned_columns = list(empty_left.columns)
    return aligned_columns


def get_aligned_rows(context: GuaranteeCalculationContext) -> tuple[AlignedRows, int | None]:
    """Relates the rows of the requested result to those of its frame, and calculates their number if it is known."""
    kwargs = context.state.node_kwarg_resolver.get(context.node)
    _check_options(kwargs)
    source, _ = _get_output_frames(context)
    if get_align_axis(kwargs) == 1:
        row_count = context.state.property_resolver.get_property(node=source, property="row_count")
        aligned_rows = (_SAME_ROWS, row_count)
        return aligned_rows
    alignment = get_row_alignment(context)
    aligned_rows = (alignment.inputs[context.output_idx], alignment.row_count)
    return aligned_rows


def get_row_alignment(context: GuaranteeCalculationContext) -> Alignment:
    """Aligns the row labels of both frames, which both results share (see `align_label_sets`)."""
    kwargs = context.state.node_kwarg_resolver.get(context.node)
    frames = (get_self(context), _get_other(context))
    label_sets = [resolve_label_set(context, node=frame) for frame in frames]
    alignment = align_label_sets(label_sets, how=get_align_join(kwargs), origin=get_origin(context))
    return alignment


def get_align_axis(kwargs: EnrichedKwargs) -> int | None:
    """Resolves the aligned axis: 0 (rows), 1 (columns), or `None` (both)."""
    axis = kwargs.get_const(keyword="axis")
    if axis is None:
        # Both axes are aligned by default.
        return None
    if axis not in _AXES:
        raise ValueError(f"DataFrame has no axis {axis!r}")
    normalized_axis = _AXES[axis]
    return normalized_axis


def get_align_join(kwargs: EnrichedKwargs) -> str:
    join = kwargs.get_const(keyword="join")
    if join not in _JOINS:
        raise ValueError(f"DataFrame.align does not support join={join!r}")
    return join


def _get_output_frames(context: GuaranteeCalculationContext) -> tuple[nodes.NodeNG, nodes.NodeNG]:
    """Returns the frame of the requested result (the first for `left`, the second for `right`) and the other frame."""
    if context.output_idx not in (0, 1):
        raise ValueError("The results of DataFrame.align must be unpacked into the left and the right frame")
    frames = (get_self(context), _get_other(context))
    output_frames = (frames[context.output_idx], frames[1 - context.output_idx])
    return output_frames


def _get_other(context: GuaranteeCalculationContext) -> nodes.NodeNG:
    kwargs = context.state.node_kwarg_resolver.get(context.node)
    other = kwargs.get(keyword="other", obj_type=nodes.NodeNG)
    return other


def _check_options(kwargs: EnrichedKwargs) -> None:
    for option in _UNSUPPORTED_OPTIONS:
        if kwargs.has(keyword=option) and is_given(kwargs, keyword=option):
            raise GuaranteeNotImplementedError(f"DataFrame.align guarantees do not support `{option}`")


def _check_fill_value(context: GuaranteeCalculationContext) -> None:
    kwargs = context.state.node_kwarg_resolver.get(context.node)
    if is_given(kwargs, keyword="fill_value"):
        raise GuaranteeNotImplementedError("DataFrame.align guarantees do not support `fill_value`")


def _calculate_added_column_property(
    context: GuaranteeCalculationContext, *, columns: list[Hashable], row_count: int | None
) -> Any:
    """A column that only the other frame has is added as an all-NaN column."""
    match context.property_name:
        case "nunique":
            prop = 0
        case "value_counts":
            prop = dict()
        case "spearman":
            # A column without values has no variance, so its correlations are undefined.
            prop = {column: float("nan") for column in columns}
        case _:
            if row_count is None:
                raise GuaranteeNotDerivableError(context, reason="Whether the added column has rows is not known")
            prop = row_count > 0
    return prop
