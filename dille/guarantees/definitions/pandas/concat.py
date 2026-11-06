from collections.abc import Sequence
from typing import Any

import astroid.nodes as nodes

from dille.guarantees.calculator import GuaranteeCalculationContext
from dille.guarantees.calculators.subscript import is_series_subscript
from dille.guarantees.decorators import guarantee

_AXIS_ALIASES = {0: 0, "index": 0, "rows": 0, 1: 1, "columns": 1}


# Column-wise concatenation aligns rows on the index, which is not tracked, so its row count is not guaranteed.
@guarantee(
    guarantee_id="PD-0016",
    api_endpoint="pandas.concat",
    applies_to=("row_count", "shape"),
    precondition=lambda context: _concatenation_axis(context) == 0,
)
def concat_rows_shape(context: GuaranteeCalculationContext) -> Any:
    """Row-wise concatenation stacks all rows; the result's columns are the joined input columns."""
    inputs = _inputs(context)
    row_count = sum(context.state.property_resolver.get_property(node=item, property="row_count") for item in inputs)
    if context.property_name == "row_count":
        return row_count
    shape = (row_count, len(_joined_columns(context, inputs)))
    return shape


@guarantee(
    guarantee_id="PD-0017",
    api_endpoint="pandas.concat",
    applies_to=("columns", "column_count"),
)
def concat_columns(context: GuaranteeCalculationContext) -> Any:
    inputs = _inputs(context)
    if _concatenation_axis(context) == 0:
        columns = _joined_columns(context, inputs)
    else:
        columns = _appended_columns(context, inputs)
    if context.property_name == "column_count":
        column_count = len(columns)
        return column_count
    if context.target_column is None:
        return columns
    if context.target_column not in columns:
        raise KeyError(f"Column {context.target_column!r} is not part of the concatenated result")
    # Mirrors the `columns` shadow property, which only reports the requested column.
    return [context.target_column]


def _concatenation_axis(context: GuaranteeCalculationContext) -> int:
    axis = context.state.node_kwarg_resolver.get(context.node).get_const("axis")
    if axis not in _AXIS_ALIASES:
        raise NotImplementedError(f"pandas.concat does not support axis {axis!r}")
    normalized_axis = _AXIS_ALIASES[axis]
    return normalized_axis


def _inputs(context: GuaranteeCalculationContext) -> list[nodes.NodeNG]:
    inputs = context.state.node_kwarg_resolver.get(context.node).get_value("objs")
    if not isinstance(inputs, nodes.List | nodes.Tuple):
        raise NotImplementedError("pandas.concat requires a literal sequence of inputs")
    if not all(_is_dataframe(context, item) for item in inputs.elts):
        raise NotImplementedError("pandas.concat guarantees support only DataFrame inputs")
    return inputs.elts


def _is_dataframe(context: GuaranteeCalculationContext, item: nodes.NodeNG) -> bool:
    shape = context.state.property_resolver.get_property(node=item, property="shape")
    is_dataframe = len(shape) == 2 and not is_series_subscript(context, node=item)
    return is_dataframe


def _input_columns(context: GuaranteeCalculationContext, inputs: Sequence[nodes.NodeNG]) -> list[list[Any]]:
    input_columns = [list(context.state.property_resolver.get_property(node=item, property="columns")) for item in inputs]
    if any(len(set(columns)) != len(columns) for columns in input_columns):
        raise NotImplementedError("pandas.concat guarantees do not support duplicate column labels")
    return input_columns


def _joined_columns(context: GuaranteeCalculationContext, inputs: Sequence[nodes.NodeNG]) -> list[Any]:
    """Calculates the column labels of row-wise concatenation, which joins the input columns."""
    input_columns = _input_columns(context, inputs)
    kwargs = context.state.node_kwarg_resolver.get(context.node)
    join = kwargs.get_const("join")
    if join == "outer":
        joined_columns = list()
        for columns in input_columns:
            joined_columns.extend(column for column in columns if column not in joined_columns)
    elif join == "inner":
        joined_columns = [column for column in input_columns[0] if all(column in columns for columns in input_columns)]
    else:
        raise NotImplementedError(f"pandas.concat does not support join {join!r}")
    if kwargs.get_const("sort"):
        joined_columns = sorted(joined_columns)
    return joined_columns


def _appended_columns(context: GuaranteeCalculationContext, inputs: Sequence[nodes.NodeNG]) -> list[Any]:
    """Calculates the column labels of column-wise concatenation, which appends the input columns."""
    if not context.state.node_kwarg_resolver.get(context.node).is_default_kwarg("keys"):
        raise NotImplementedError("pandas.concat with keys creates hierarchical column labels")
    appended_columns = list()
    for columns in _input_columns(context, inputs):
        appended_columns.extend(columns)
    if len(set(appended_columns)) != len(appended_columns):
        raise NotImplementedError("pandas.concat guarantees do not support duplicate column labels")
    return appended_columns
