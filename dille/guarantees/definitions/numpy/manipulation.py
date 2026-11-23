"""
Guarantees of NumPy's array concatenation functions: `concatenate`, `vstack`, `hstack`, and `column_stack`.

- The shape follows NumPy's rule that all inputs share every dimension except the concatenation axis.
- `hstack` and `column_stack` join the columns of their inputs side by side, so every column keeps the properties of
  the input it comes from. A 1-D input of `column_stack` (e.g., a Series) becomes a single column.
- Correlations are calculated against every column of the result, including the columns of the other inputs, so they
  are not derivable when several arrays are joined.
- The result is always a NumPy array.
"""

import math
from collections.abc import Sequence
from typing import Any

import astroid.nodes as nodes
from pandas.api.types import is_numeric_dtype, pandas_dtype

from dille.guarantees.calculator import GuaranteeCalculationContext
from dille.guarantees.calculators.index_lineage import INDEX_LINEAGE, NoIndex
from dille.guarantees.calculators.shadow_properties.annotations import COLUMN_STATISTIC_TAG, CORRELATION_TAG
from dille.guarantees.calculators.shadow_properties.registry import load_shadow_properties
from dille.guarantees.calculators.subscript import is_series_subscript
from dille.guarantees.decorators import guarantee, multi_guarantee, non_derivable_guarantee
from dille.guarantees.guarantee_not_implemented_error import GuaranteeNotImplementedError
from dille.guarantees.util import select_target_columns
from dille.util.check_type import check_type

_SHAPE_PROPERTIES = ("row_count", "column_count", "shape")
_HSTACK_ENDPOINT = "numpy.hstack"
_COLUMN_STACK_ENDPOINT = "numpy.column_stack"
_SHADOW_PROPERTIES = load_shadow_properties()
_COLUMN_STATISTICS = tuple(name for name, prop in _SHADOW_PROPERTIES.items() if COLUMN_STATISTIC_TAG in prop.tags)
_CORRELATION_PROPERTIES = tuple(name for name, prop in _SHADOW_PROPERTIES.items() if CORRELATION_TAG in prop.tags)


@guarantee(
    guarantee_id="NA-0002",
    api_endpoint="numpy.concatenate",
    applies_to=_SHAPE_PROPERTIES,
)
def concatenate_shape(context: GuaranteeCalculationContext) -> Any:
    shapes = _input_shapes(context, data_parameter="arrays")
    kwargs = context.state.node_kwarg_resolver.get(context.node)
    axis = kwargs.get_const(keyword="axis")
    if axis is None:
        # `axis=None` flattens all inputs before concatenating them.
        shapes = [(math.prod(shape),) for shape in shapes]
        axis = 0
    shape = _concatenated_shape(shapes, axis=axis)
    prop = _select_shape_property(context, shape)
    return prop


@guarantee(
    guarantee_id="NA-0003",
    api_endpoint="numpy.vstack",
    applies_to=_SHAPE_PROPERTIES,
)
def vstack_shape(context: GuaranteeCalculationContext) -> Any:
    shapes = _input_shapes(context, data_parameter="tup")
    # `vstack` promotes one-dimensional inputs to single rows.
    shapes = [(1, *shape) if len(shape) == 1 else shape for shape in shapes]
    shape = _concatenated_shape(shapes, axis=0)
    prop = _select_shape_property(context, shape)
    return prop


@guarantee(
    guarantee_id="NA-0004",
    api_endpoint=_HSTACK_ENDPOINT,
    applies_to=_SHAPE_PROPERTIES,
)
def hstack_shape(context: GuaranteeCalculationContext) -> Any:
    shapes = _input_shapes(context, data_parameter="tup")
    # `hstack` concatenates one-dimensional inputs along their only axis.
    is_one_dimensional = all(len(shape) == 1 for shape in shapes)
    axis = 0 if is_one_dimensional else 1
    shape = _concatenated_shape(shapes, axis=axis)
    prop = _select_shape_property(context, shape)
    return prop


@guarantee(
    guarantee_id="NA-0005",
    api_endpoint=_HSTACK_ENDPOINT,
    applies_to=("columns", *_COLUMN_STATISTICS),
)
def hstack_column_properties(context: GuaranteeCalculationContext) -> Any:
    """
    `hstack` places the columns of 2-D inputs side by side, so every column keeps the label and the values of the input
    it comes from. A column's properties are therefore inherited from that input, like `pandas.concat` along columns.
    """
    inputs = _input_arrays(context, data_parameter="tup")
    input_columns = _hstack_input_columns(context, inputs)
    columns = [column for columns in input_columns for column in columns]
    if context.property_name == "columns":
        target_columns = select_target_columns(context, columns)
        return target_columns
    if columns.count(context.target_column) > 1:
        raise GuaranteeNotImplementedError("numpy.hstack guarantees do not support duplicate column labels")
    owners = [item for item, columns in zip(inputs, input_columns) if context.target_column in columns]
    if len(owners) == 0:
        raise KeyError(f"Column {context.target_column!r} is not part of the stacked result")
    _require_uniform_numeric_kind(context, inputs, input_columns)
    owner = owners[0]
    prop = context.state.property_resolver.get_property(
        node=owner, property=context.property_name, column_name=context.target_column
    )
    return prop


@non_derivable_guarantee(
    guarantee_id="NA-0006",
    api_endpoint=_HSTACK_ENDPOINT,
    applies_to=_CORRELATION_PROPERTIES,
    precondition=lambda context: _has_several_inputs(context, data_parameter="tup"),
    reason="Correlations between columns of different inputs depend on how their rows are jointly distributed",
)
def hstack_correlation_across_inputs() -> None:
    """The correlations of a column are calculated against every column, including those of the other inputs."""


@guarantee(
    guarantee_id="NA-0009",
    api_endpoint=_COLUMN_STACK_ENDPOINT,
    applies_to=("columns", *_COLUMN_STATISTICS),
)
def column_stack_column_properties(context: GuaranteeCalculationContext) -> Any:
    """
    `column_stack` mirrors `hstack` (NA-0005), except that every 1-D input (e.g., a Series) becomes one column, which
    keeps its label. Every column keeps the values of the input it comes from, so its properties are inherited.
    """
    inputs = _input_arrays(context, data_parameter="tup")
    input_columns = _column_stack_input_columns(context, inputs)
    columns = [column for columns in input_columns for column in columns]
    if context.property_name == "columns":
        target_columns = select_target_columns(context, columns)
        return target_columns
    if columns.count(context.target_column) > 1:
        raise GuaranteeNotImplementedError("numpy.column_stack guarantees do not support duplicate column labels")
    owners = [item for item, columns in zip(inputs, input_columns) if context.target_column in columns]
    if len(owners) == 0:
        raise KeyError(f"Column {context.target_column!r} is not part of the stacked result")
    _require_uniform_numeric_kind(context, inputs, input_columns)
    owner = owners[0]
    prop = context.state.property_resolver.get_property(
        node=owner, property=context.property_name, column_name=context.target_column
    )
    return prop


@non_derivable_guarantee(
    guarantee_id="NA-0010",
    api_endpoint=_COLUMN_STACK_ENDPOINT,
    applies_to=_CORRELATION_PROPERTIES,
    precondition=lambda context: _has_several_inputs(context, data_parameter="tup"),
    reason="Correlations between columns of different inputs depend on how their rows are jointly distributed",
)
def column_stack_correlation_across_inputs() -> None:
    """The correlations of a column are calculated against every column, including those of the other inputs (cf. NA-0006)."""


@multi_guarantee(
    guarantee_id="NA-0007",
    api_endpoints=("numpy.concatenate", "numpy.vstack", _HSTACK_ENDPOINT),
    applies_to=("is_nd_array",),
)
def concatenation_is_nd_array(context: GuaranteeCalculationContext) -> bool:
    # NumPy concatenation always returns an array.
    return True


@multi_guarantee(
    guarantee_id="NA-0014",
    api_endpoints=("numpy.concatenate", "numpy.vstack", _HSTACK_ENDPOINT, _COLUMN_STACK_ENDPOINT),
    applies_to=(INDEX_LINEAGE,),
)
def numpy_manipulation_index(context: GuaranteeCalculationContext) -> NoIndex:
    """Stacking returns an array, which identifies its rows by position only, whatever the indexes of its inputs."""
    lineage = NoIndex()
    return lineage


def _has_several_inputs(context: GuaranteeCalculationContext, *, data_parameter: str) -> bool:
    arrays = _input_arrays(context, data_parameter=data_parameter)
    has_several_inputs = len(arrays) > 1
    return has_several_inputs


def _input_shapes(context: GuaranteeCalculationContext, *, data_parameter: str) -> list[tuple[int, ...]]:
    arrays = _input_arrays(context, data_parameter=data_parameter)
    shapes = list()
    for array in arrays:
        shape = context.state.property_resolver.get_property(node=array, property="shape")
        shapes.append(tuple(shape))
    return shapes


def _input_arrays(context: GuaranteeCalculationContext, *, data_parameter: str) -> list[nodes.NodeNG]:
    kwargs = context.state.node_kwarg_resolver.get(context.node)
    arrays = kwargs.get_value(keyword=data_parameter)
    arrays = check_type(arrays, (nodes.List, nodes.Tuple))
    array_nodes = arrays.elts
    return array_nodes


def _concatenated_shape(shapes: Sequence[tuple[int, ...]], *, axis: int) -> tuple[int, ...]:
    """Follows NumPy's rule: all inputs share every dimension except the concatenation axis."""
    dimensions = {len(shape) for shape in shapes}
    if len(dimensions) != 1:
        raise ValueError("NumPy concatenation requires inputs with the same number of dimensions")
    ndim = dimensions.pop()
    if not -ndim <= axis < ndim:
        raise ValueError(f"Axis {axis} is out of bounds for {ndim}-dimensional inputs")
    axis = axis % ndim
    other_dimensions = {shape[:axis] + shape[axis + 1 :] for shape in shapes}
    if len(other_dimensions) != 1:
        raise ValueError("NumPy concatenation requires matching dimensions outside the concatenation axis")
    shape = list(shapes[0])
    shape[axis] = sum(item[axis] for item in shapes)
    shape = tuple(shape)
    return shape


def _select_shape_property(context: GuaranteeCalculationContext, shape: tuple[int, ...]) -> Any:
    if context.property_name == "shape":
        return shape
    if context.property_name == "row_count":
        row_count = shape[0]
        return row_count
    if len(shape) != 2:
        raise ValueError("column_count is defined only for two-dimensional results")
    column_count = shape[1]
    return column_count


def _hstack_input_columns(context: GuaranteeCalculationContext, inputs: Sequence[nodes.NodeNG]) -> list[list[Any]]:
    """Returns the column labels of every input, which must be 2-D: `hstack` joins 1-D inputs into one long array."""
    input_columns = list()
    for item in inputs:
        shape = context.state.property_resolver.get_property(node=item, property="shape")
        is_series = is_series_subscript(context, node=item)
        if len(shape) != 2 or is_series:
            raise GuaranteeNotImplementedError("numpy.hstack column guarantees support only 2-D inputs")
        item_columns = context.state.property_resolver.get_property(node=item, property="columns")
        columns = list(item_columns)
        input_columns.append(columns)
    return input_columns


def _require_uniform_numeric_kind(
    context: GuaranteeCalculationContext, inputs: Sequence[nodes.NodeNG], input_columns: list[list[Any]]
) -> None:
    """NumPy converts every value to a string or an object when numeric and non-numeric columns are stacked together."""
    numeric_kinds = set()
    for item, columns in zip(inputs, input_columns):
        for column in columns:
            dtype = context.state.property_resolver.get_property(node=item, property="dtype", column_name=column)
            pandas_column_dtype = pandas_dtype(dtype)
            is_numeric = is_numeric_dtype(pandas_column_dtype)
            numeric_kinds.add(is_numeric)
    if len(numeric_kinds) > 1:
        raise GuaranteeNotImplementedError("numpy.hstack converts the values of mixed numeric and other columns")


def _column_stack_input_columns(context: GuaranteeCalculationContext, inputs: Sequence[nodes.NodeNG]) -> list[list[Any]]:
    """Returns the column labels of every input: a 1-D input (e.g., a Series) is a single column with its own label."""
    input_columns = list()
    for item in inputs:
        shape = context.state.property_resolver.get_property(node=item, property="shape")
        item_columns = context.state.property_resolver.get_property(node=item, property="columns")
        columns = list(item_columns)
        if len(shape) not in (1, 2) or (len(shape) == 1 and len(columns) != 1):
            raise GuaranteeNotImplementedError("numpy.column_stack column guarantees support only 1-D and 2-D inputs")
        input_columns.append(columns)
    return input_columns
