from typing import Any

import astroid.nodes as nodes

from dille.guarantees.calculator import GuaranteeCalculationContext
from dille.guarantees.calculators.basics import inherit_property
from dille.guarantees.calculators.index_lineage import INDEX_PROPERTIES, is_mask_or_slice
from dille.guarantees.calculators.subscript import column_count_after_subscript, columns_after_subscript, shape_after_subscript
from dille.guarantees.decorators import guarantee, non_derivable_guarantee

_SUBSCRIPT_ENDPOINT = "dille.guarantees.subscript"


@guarantee(
    guarantee_id="SUB-0001",
    api_endpoint=_SUBSCRIPT_ENDPOINT,
    applies_to=("columns",),
)
def subscript_columns(context: GuaranteeCalculationContext) -> list[str]:
    return columns_after_subscript(context)


@guarantee(
    guarantee_id="SUB-0002",
    api_endpoint=_SUBSCRIPT_ENDPOINT,
    applies_to=("shape",),
    precondition=lambda context: not filters_rows(context),
)
def subscript_shape(context: GuaranteeCalculationContext) -> tuple[int, int]:
    return shape_after_subscript(context)


@guarantee(
    guarantee_id="SUB-0003",
    api_endpoint=_SUBSCRIPT_ENDPOINT,
    applies_to=("column_count",),
)
def subscript_column_count(context: GuaranteeCalculationContext) -> int:
    return column_count_after_subscript(context)


@guarantee(
    guarantee_id="SUB-0004",
    api_endpoint=_SUBSCRIPT_ENDPOINT,
    applies_to=("*",),
    applies_not_to=("columns", "shape", "column_count", "row_count", *INDEX_PROPERTIES),
)
def subscript_inherited_property(context: GuaranteeCalculationContext) -> Any:
    # TODO: Statistics are also inherited after a boolean mask or a slice, which keeps only some of the rows. They should
    # be calculated like those of `DataFrame.query`.
    return inherit_property(context, data_parameter="self")


@guarantee(
    guarantee_id="SUB-0005",
    api_endpoint=_SUBSCRIPT_ENDPOINT,
    applies_to=("row_count",),
    precondition=lambda context: not filters_rows(context),
)
def subscript_row_count(context: GuaranteeCalculationContext) -> int:
    """A subscript that is not a boolean mask or a slice (e.g., a column selection) keeps every row."""
    return inherit_property(context, data_parameter="self")


@non_derivable_guarantee(
    guarantee_id="SUB-0006",
    api_endpoint=_SUBSCRIPT_ENDPOINT,
    applies_to=("row_count", "shape"),
    precondition=lambda context: filters_rows(context),
    reason="A boolean mask or a slice keeps the rows that it selects, whose number depends on the data",
)
def subscript_filtered_rows() -> None:
    """The rows that a mask selects depend on the data, and a slice may exceed the number of rows."""


def filters_rows(context: GuaranteeCalculationContext) -> bool:
    """
    Tests whether a subscript (`df[key]`) is syntactically a boolean mask or a slice, which keeps only some of the rows.
    Other keys (e.g., column labels) keep every row; keys that are not recognized are treated as such, as before. This
    never raises, so the preconditions that depend on it are complementary.
    """
    try:
        kwargs = context.state.node_kwarg_resolver.get(context.node)
        key = kwargs.get_node(keyword="slice")
        is_row_filter = is_mask_or_slice(context, node=key) or _is_boolean_list(context, node=key)
    except Exception:
        # Keys that cannot be inspected are not recognized as row filters.
        return False
    return is_row_filter


def _is_boolean_list(context: GuaranteeCalculationContext, *, node: nodes.NodeNG) -> bool:
    value = node
    if isinstance(value, nodes.Name):
        value = context.state.data_tracer.resolve_to_assigned_value_node(value)
    if not isinstance(value, nodes.List | nodes.Tuple) or len(value.elts) == 0:
        # Only a non-empty literal list can be recognized as a mask.
        return False
    is_mask = all(isinstance(element, nodes.Const) and isinstance(element.value, bool) for element in value.elts)
    return is_mask
