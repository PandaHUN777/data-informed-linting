from typing import Generator, Tuple

import astroid.nodes as nodes

from dille.astroid_tools.types import AstroidName
from dille.guarantees.calculator import GuaranteeCalculationContext


def columns_after_subscript(context: GuaranteeCalculationContext) -> list[str]:
    kwargs = context.state.node_kwarg_resolver.get(context.node)
    slice_node = kwargs.get(keyword="slice")
    columns = __columns_after_subscript(slice_node, context)
    columns = list(columns)
    return columns


def __columns_after_subscript(slice_node: nodes.NodeNG, context: GuaranteeCalculationContext) -> Generator[str, None, None]:
    """Helper method that can somewhat resolve the value of the columns."""
    if isinstance(slice_node, nodes.Const):
        yield slice_node.value
    elif isinstance(slice_node, nodes.List):
        for ele in slice_node.elts:
            if not isinstance(ele, nodes.NodeNG):
                raise TypeError(f"Expected an AST node in the subscript list, got {type(ele).__name__}")
            col = __columns_after_subscript(ele, context)
            yield from col
    elif isinstance(slice_node, AstroidName):
        value = context.state.data_tracer.resolve_to_assigned_value_node(slice_node)
        if isinstance(value, nodes.Const | nodes.List):
            yield from __columns_after_subscript(value, context)
        else:
            columns = context.state.property_resolver.get_properties(node=slice_node, properties="columns")
            yield from columns
    else:
        raise NotImplementedError(f"`columns_after_subscript` with `{type(slice_node)=}`.")


def column_count_after_subscript(context: GuaranteeCalculationContext) -> int:
    cols = columns_after_subscript(context)
    n_cols = len(cols)
    return n_cols


def shape_after_subscript(context: GuaranteeCalculationContext) -> Tuple[int, int]:
    n_cols = column_count_after_subscript(context)
    kwargs = context.state.node_kwarg_resolver.get(context.node)
    df = kwargs.get(keyword="self")
    shape = context.state.property_resolver.get_properties(node=df, properties="shape")
    new_shape = (shape[0], n_cols)
    return new_shape
