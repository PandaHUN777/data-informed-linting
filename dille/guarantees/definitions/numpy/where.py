"""
Guarantees of `numpy.where`. With three arguments, it picks every element from `x` or `y` depending on `condition`, so
the result has the broadcast shape of the three arguments. With only a condition, it returns the indices of the
non-zero elements, which are not tabular data.
"""

from typing import Any

import astroid.nodes as nodes

from dille.astroid_tools.kwargs.util import is_given
from dille.astroid_tools.types import AstroidName
from dille.guarantees.calculator import GuaranteeCalculationContext
from dille.guarantees.calculators.index_lineage import INDEX_LINEAGE, NoIndex
from dille.guarantees.decorators import guarantee, non_derivable_guarantee
from dille.guarantees.guarantee_not_implemented_error import GuaranteeNotImplementedError
from dille.guarantees.util import select_target_columns

_ENDPOINT = "numpy.where"
_ARGUMENTS = ("condition", "x", "y")
# Operations that keep the shape (and, by the label convention, the columns) of their only array operand.
_ELEMENTWISE_NODES = (nodes.Compare, nodes.BinOp, nodes.UnaryOp, nodes.BoolOp)


@guarantee(
    guarantee_id="NA-0011",
    api_endpoint=_ENDPOINT,
    applies_to=("columns",),
)
def where_columns(context: GuaranteeCalculationContext) -> list[Any]:
    """
    The result has the broadcast shape of `condition`, `x`, and `y`, usually that of the condition (e.g.,
    `numpy.where(df["a"] > 0, 1, 0)`). Following the label convention, it keeps the labels of its array arguments,
    which must agree; scalars broadcast to every column.
    """
    kwargs = context.state.node_kwarg_resolver.get(context.node)
    if not is_given(kwargs, keyword="x") or not is_given(kwargs, keyword="y"):
        raise ValueError("numpy.where with only a condition returns the indices of the non-zero elements")
    argument_columns = list()
    for keyword in _ARGUMENTS:
        columns = _get_argument_columns(context, node=kwargs.get_node(keyword=keyword))
        if columns is not None:
            argument_columns.append(columns)
    if len(argument_columns) == 0:
        raise GuaranteeNotImplementedError("numpy.where of scalars returns a scalar")
    first_columns = argument_columns[0]
    if any(columns != first_columns for columns in argument_columns[1:]):
        raise GuaranteeNotImplementedError("numpy.where guarantees require array arguments with the same columns")
    target_columns = select_target_columns(context, first_columns)
    return target_columns


@non_derivable_guarantee(
    guarantee_id="NA-0012",
    api_endpoint=_ENDPOINT,
    applies_to=("nunique", "hasna", "spearman"),
    reason="Which cells are replaced depends on an arbitrary per-cell condition",
)
def where_statistics() -> None:
    """The condition is evaluated on the data, element by element."""


@guarantee(
    guarantee_id="NA-0015",
    api_endpoint=_ENDPOINT,
    applies_to=(INDEX_LINEAGE,),
)
def numpy_where_index(context: GuaranteeCalculationContext) -> NoIndex:
    """`numpy.where` returns an array, which identifies its rows by position only, whatever the index of its input."""
    lineage = NoIndex()
    return lineage


def _get_argument_columns(context: GuaranteeCalculationContext, *, node: nodes.NodeNG) -> list[Any] | None:
    """Returns the columns of an array argument, or `None` for a scalar, which broadcasts to every element."""
    value = node
    if isinstance(node, AstroidName):
        value = context.state.data_tracer.resolve_to_assigned_value_node(node)
    if isinstance(value, nodes.Const):
        # A scalar has no columns.
        return None
    if isinstance(value, _ELEMENTWISE_NODES):
        operands = list(value.get_children())
        operand_columns = [_get_argument_columns(context, node=operand) for operand in operands]
        array_columns = [columns for columns in operand_columns if columns is not None]
        if len(array_columns) == 0:
            # An expression of scalars is a scalar.
            return None
        if any(columns != array_columns[0] for columns in array_columns[1:]):
            raise GuaranteeNotImplementedError("Elementwise operations on arrays with different columns are not supported")
        columns = array_columns[0]
        return columns
    data_columns = context.state.property_resolver.get_property(node=node, property="columns")
    columns = list(data_columns)
    return columns
