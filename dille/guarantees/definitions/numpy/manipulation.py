import math
from collections.abc import Sequence
from typing import Any

import astroid.nodes as nodes

from dille.guarantees.calculator import GuaranteeCalculationContext
from dille.guarantees.decorators import guarantee

_SHAPE_PROPERTIES = ("row_count", "column_count", "shape")


@guarantee(
    guarantee_id="NA-0002",
    api_endpoint="numpy.concatenate",
    applies_to=_SHAPE_PROPERTIES,
)
def concatenate_shape(context: GuaranteeCalculationContext) -> Any:
    shapes = _input_shapes(context, data_parameter="arrays")
    axis = context.state.node_kwarg_resolver.get(context.node).get_const("axis")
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
    api_endpoint="numpy.hstack",
    applies_to=_SHAPE_PROPERTIES,
)
def hstack_shape(context: GuaranteeCalculationContext) -> Any:
    shapes = _input_shapes(context, data_parameter="tup")
    # `hstack` concatenates one-dimensional inputs along their only axis.
    axis = 0 if all(len(shape) == 1 for shape in shapes) else 1
    shape = _concatenated_shape(shapes, axis=axis)
    prop = _select_shape_property(context, shape)
    return prop


def _input_shapes(context: GuaranteeCalculationContext, *, data_parameter: str) -> list[tuple[int, ...]]:
    kwargs = context.state.node_kwarg_resolver.get(context.node)
    arrays = kwargs.get_value(data_parameter)
    if not isinstance(arrays, nodes.List | nodes.Tuple):
        raise NotImplementedError("NumPy concatenation requires a literal sequence of inputs")
    shapes = [tuple(context.state.property_resolver.get_property(node=array, property="shape")) for array in arrays.elts]
    return shapes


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
        raise NotImplementedError("column_count is defined only for two-dimensional results")
    column_count = shape[1]
    return column_count
