from collections.abc import Sequence
from typing import Any

import astroid.nodes as nodes

from dille.guarantees.calculator import GuaranteeCalculationContext
from dille.guarantees.calculators.shadow_properties.annotations import COLUMN_STATISTIC_TAG
from dille.guarantees.calculators.shadow_properties.registry import load_shadow_properties
from dille.guarantees.calculators.subscript import is_series_subscript
from dille.guarantees.decorators import guarantee, non_derivable_guarantee
from dille.guarantees.guarantee_not_implemented_error import GuaranteeNotImplementedError
from dille.guarantees.util import select_target_columns
from dille.util.check_type import check_type

_ENDPOINT = "pandas.concat"
_AXIS_ALIASES = dict([(0, 0), ("index", 0), ("rows", 0), (1, 1), ("columns", 1)])
_SHADOW_PROPERTIES = load_shadow_properties()
_COLUMN_STATISTICS = tuple(name for name, prop in _SHADOW_PROPERTIES.items() if COLUMN_STATISTIC_TAG in prop.tags)


# Column-wise concatenation aligns rows on the index, which is not tracked, so its row count is not guaranteed.
@guarantee(
    guarantee_id="PD-0016",
    api_endpoint=_ENDPOINT,
    applies_to=("row_count", "shape"),
    precondition=lambda context: not _is_columnwise(context),
)
def concat_rows_shape(context: GuaranteeCalculationContext) -> Any:
    """Row-wise concatenation stacks all rows; the result's columns are the joined input columns."""
    inputs = _inputs(context)
    row_count = 0
    for item in inputs:
        item_row_count = context.state.property_resolver.get_property(node=item, property="row_count")
        row_count += item_row_count
    if context.property_name == "row_count":
        return row_count
    joined_columns = _joined_columns(context, inputs)
    shape = (row_count, len(joined_columns))
    return shape


@guarantee(
    guarantee_id="PD-0017",
    api_endpoint=_ENDPOINT,
    applies_to=("columns", "column_count"),
)
def concat_columns(context: GuaranteeCalculationContext) -> Any:
    inputs = _inputs(context)
    is_columnwise = _is_columnwise(context)
    if is_columnwise:
        columns = _appended_columns(context, inputs)
    else:
        columns = _joined_columns(context, inputs)
    if context.property_name == "column_count":
        column_count = len(columns)
        return column_count
    target_columns = select_target_columns(context, columns)
    return target_columns


@guarantee(
    guarantee_id="PD-0019",
    api_endpoint=_ENDPOINT,
    applies_to=("value_counts", "nunique"),
    precondition=lambda context: not _is_columnwise_inner_join(context),
)
def concat_value_counts(context: GuaranteeCalculationContext) -> Any:
    """
    Row-wise concatenation stacks the values of a column, so its value counts are summed over the inputs that contain
    it (the missing values of the others are not counted). Column-wise concatenation with an outer join keeps every row
    of every input exactly once (pandas raises otherwise), so a column keeps the values of the input it comes from.
    """
    inputs = _inputs(context)
    is_columnwise = _is_columnwise(context)
    if is_columnwise:
        owner, source_column = _get_column_source(context, inputs)
        prop = context.state.property_resolver.get_property(
            node=owner, property=context.property_name, column_name=source_column
        )
        return prop
    value_counts = _stacked_value_counts(context, inputs)
    if context.property_name == "nunique":
        nunique = sum(1 for count in value_counts.values() if count > 0)
        return nunique
    return value_counts


@non_derivable_guarantee(
    guarantee_id="PD-0020",
    api_endpoint=_ENDPOINT,
    applies_to=_COLUMN_STATISTICS,
    precondition=lambda context: _is_columnwise_inner_join(context),
    reason="An inner join along the columns removes the rows whose index labels are missing from any input",
)
def concat_columnwise_inner_join_statistics() -> None:
    """The index is not tracked, so which rows remain is unknown."""


@non_derivable_guarantee(
    guarantee_id="PD-0021",
    api_endpoint=_ENDPOINT,
    applies_to=("row_count", "shape"),
    precondition=lambda context: _is_columnwise(context),
    reason="Column-wise concatenation aligns the rows of the inputs on their index labels",
)
def concat_columnwise_rows() -> None:
    """The index is not tracked, so how many rows the inputs have in common is unknown."""


@guarantee(
    guarantee_id="PD-0022",
    api_endpoint=_ENDPOINT,
    applies_to=("is_nd_array",),
)
def concat_is_nd_array(context: GuaranteeCalculationContext) -> bool:
    # `pandas.concat` of DataFrames always returns a DataFrame.
    return False


def _is_columnwise_inner_join(context: GuaranteeCalculationContext) -> bool:
    is_columnwise = _is_columnwise(context)
    if not is_columnwise:
        # Row-wise concatenation keeps every row, whatever the join.
        return False
    kwargs = context.state.node_kwarg_resolver.get(context.node)
    join = kwargs.get_const(keyword="join")
    is_inner_join = join == "inner"
    return is_inner_join


def _is_columnwise(context: GuaranteeCalculationContext) -> bool:
    axis = _concatenation_axis(context)
    is_columnwise = axis == 1
    return is_columnwise


def _concatenation_axis(context: GuaranteeCalculationContext) -> int:
    kwargs = context.state.node_kwarg_resolver.get(context.node)
    axis = kwargs.get_const(keyword="axis")
    if axis not in _AXIS_ALIASES:
        raise ValueError(f"pandas.concat has no axis {axis!r}")
    normalized_axis = _AXIS_ALIASES[axis]
    return normalized_axis


def _inputs(context: GuaranteeCalculationContext) -> list[nodes.NodeNG]:
    kwargs = context.state.node_kwarg_resolver.get(context.node)
    inputs = kwargs.get_value(keyword="objs")
    inputs = check_type(inputs, (nodes.List, nodes.Tuple))
    input_nodes = inputs.elts
    for item in input_nodes:
        is_dataframe = _is_dataframe(context, item=item)
        if not is_dataframe:
            raise GuaranteeNotImplementedError("pandas.concat guarantees support only DataFrame inputs")
    return input_nodes


def _is_dataframe(context: GuaranteeCalculationContext, *, item: nodes.NodeNG) -> bool:
    shape = context.state.property_resolver.get_property(node=item, property="shape")
    if len(shape) != 2:
        # Only two-dimensional data can be a DataFrame.
        return False
    is_series = is_series_subscript(context, node=item)
    is_dataframe = not is_series
    return is_dataframe


def _get_column_source(context: GuaranteeCalculationContext, inputs: Sequence[nodes.NodeNG]) -> tuple[nodes.NodeNG, Any]:
    """Finds the input of column-wise concatenation that holds the target column, and its label in that input."""
    columns = _appended_columns(context, inputs)
    if context.target_column not in columns:
        raise KeyError(f"Column {context.target_column!r} is not part of the concatenated result")
    input_columns = _input_columns(context, inputs)
    sources = [(item, column) for item, item_columns in zip(inputs, input_columns) for column in item_columns]
    column_index = columns.index(context.target_column)
    source = sources[column_index]
    return source


def _stacked_value_counts(context: GuaranteeCalculationContext, inputs: Sequence[nodes.NodeNG]) -> dict[Any, int]:
    """Sums the value counts of the target column over the inputs of row-wise concatenation that contain it."""
    joined_columns = _joined_columns(context, inputs)
    if context.target_column not in joined_columns:
        raise KeyError(f"Column {context.target_column!r} is not part of the concatenated result")
    input_columns = _input_columns(context, inputs)
    value_counts = dict()
    for item, columns in zip(inputs, input_columns):
        if context.target_column not in columns:
            continue
        dtype = context.state.property_resolver.get_property(node=item, property="dtype", column_name=context.target_column)
        dtype_name = str(dtype)
        if dtype_name == "category":
            raise GuaranteeNotImplementedError(
                "Categorical value counts include unused categories, and concatenation can change the categories"
            )
        item_value_counts = context.state.property_resolver.get_property(
            node=item, property="value_counts", column_name=context.target_column
        )
        for value, count in item_value_counts.items():
            value_counts[value] = value_counts.get(value, 0) + count
    # Keeps the descending-count order of `Series.value_counts`; `sorted` is stable, so ties keep their order.
    sorted_items = sorted(value_counts.items(), key=lambda item: item[1], reverse=True)
    sorted_value_counts = dict(sorted_items)
    return sorted_value_counts


def _joined_columns(context: GuaranteeCalculationContext, inputs: Sequence[nodes.NodeNG]) -> list[Any]:
    """Calculates the column labels of row-wise concatenation, which joins the input columns."""
    input_columns = _input_columns(context, inputs)
    kwargs = context.state.node_kwarg_resolver.get(context.node)
    join = kwargs.get_const(keyword="join")
    if join == "outer":
        joined_columns = list()
        for columns in input_columns:
            for column in columns:
                if column not in joined_columns:
                    joined_columns.append(column)
    elif join == "inner":
        first_columns = input_columns[0]
        joined_columns = [column for column in first_columns if all(column in columns for columns in input_columns)]
    else:
        raise ValueError(f"pandas.concat only supports an inner or outer join, received {join!r}")
    sort = kwargs.get_const(keyword="sort")
    if sort:
        joined_columns = sorted(joined_columns)
    return joined_columns


def _appended_columns(context: GuaranteeCalculationContext, inputs: Sequence[nodes.NodeNG]) -> list[Any]:
    """
    Calculates the column labels of column-wise concatenation, which appends the input columns. With `ignore_index`,
    pandas labels the columns by position instead.
    """
    kwargs = context.state.node_kwarg_resolver.get(context.node)
    has_default_keys = kwargs.is_default_kwarg(keyword="keys")
    if not has_default_keys:
        raise GuaranteeNotImplementedError("pandas.concat with keys creates hierarchical column labels")
    input_columns = _input_columns(context, inputs)
    appended_columns = list()
    for columns in input_columns:
        appended_columns.extend(columns)
    ignore_index = kwargs.get_const(keyword="ignore_index")
    if ignore_index:
        positional_columns = list(range(len(appended_columns)))
        return positional_columns
    if len(set(appended_columns)) != len(appended_columns):
        raise GuaranteeNotImplementedError("pandas.concat guarantees do not support duplicate column labels")
    return appended_columns


def _input_columns(context: GuaranteeCalculationContext, inputs: Sequence[nodes.NodeNG]) -> list[list[Any]]:
    input_columns = list()
    for item in inputs:
        item_columns = context.state.property_resolver.get_property(node=item, property="columns")
        columns = list(item_columns)
        if len(set(columns)) != len(columns):
            raise GuaranteeNotImplementedError("pandas.concat guarantees do not support duplicate column labels")
        input_columns.append(columns)
    return input_columns
