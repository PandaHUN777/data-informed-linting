"""Helpers shared by the guarantees of `sklearn.utils.resample` and `sklearn.utils.shuffle`."""

from typing import Any

import astroid.nodes as nodes

from dille.astroid_tools.kwargs.util import is_given
from dille.guarantees.calculator import GuaranteeCalculationContext

# The properties of the sampled arrays that are propagated as if nothing was sampled.
PROPAGATED_PROPERTIES = ("columns", "column_count", "nunique", "value_counts", "hasna", "spearman")
ROW_STRUCTURE_PROPERTIES = ("row_count", "shape")


def get_sampled_input(context: GuaranteeCalculationContext) -> nodes.NodeNG:
    """Returns the input array that corresponds to the requested output (the only one if the result is not unpacked)."""
    kwargs = context.state.node_kwarg_resolver.get(context.node)
    arrays = kwargs.get(keyword="arrays")
    input_idx = 0 if context.output_idx is None else context.output_idx
    if context.output_idx is None and len(arrays) != 1:
        raise ValueError("The results of sampling several arrays must be unpacked")
    if input_idx >= len(arrays):
        raise IndexError(f"Sampling {len(arrays)} arrays has no output {input_idx}")
    data = arrays[input_idx]
    return data


def inherit_sampled_input(context: GuaranteeCalculationContext) -> Any:
    """Design decision (sampling): every statistic of the corresponding input is inherited as if nothing was sampled."""
    data = get_sampled_input(context)
    prop = context.state.property_resolver.get_property(
        node=data, property=context.property_name, column_name=context.target_column
    )
    return prop


def has_static_sample_count(context: GuaranteeCalculationContext) -> bool:
    """Tests whether `n_samples` is a constant or not given, which fixes the number of rows without running the code."""
    kwargs = context.state.node_kwarg_resolver.get(context.node)
    if not is_given(kwargs, keyword="n_samples"):
        # Every row is sampled.
        return True
    try:
        n_samples = kwargs.get_const(keyword="n_samples")
    except NotImplementedError:
        # The sample count is computed at runtime.
        return False
    is_static = isinstance(n_samples, int) and not isinstance(n_samples, bool)
    return is_static


def calculate_sampled_row_structure(context: GuaranteeCalculationContext, *, allows_more_rows: bool) -> Any:
    """
    Design decision (sampling): the rows follow from the input's `row_count` and the explicit `n_samples` only; the
    other dimensions are those of the input.
    """
    data = get_sampled_input(context)
    input_row_count = context.state.property_resolver.get_property(node=data, property="row_count")
    kwargs = context.state.node_kwarg_resolver.get(context.node)
    row_count = input_row_count
    if is_given(kwargs, keyword="n_samples"):
        row_count = kwargs.get_const(keyword="n_samples")
    if row_count > input_row_count and not allows_more_rows:
        raise ValueError(f"Cannot sample {row_count} out of arrays with dim {input_row_count} without replacement")
    if context.property_name == "row_count":
        return row_count
    input_shape = context.state.property_resolver.get_property(
        node=data, property="shape", column_name=context.target_column
    )
    shape = (row_count, *input_shape[1:])
    return shape
