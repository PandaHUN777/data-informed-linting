from typing import Any

import astroid.nodes as nodes
import numpy

from dille.guarantees.calculator import GuaranteeCalculationContext
from dille.guarantees.calculators.index_lineage import INDEX_PROPERTIES
from dille.guarantees.calculators.index_lineage_helpers import subset_index_property
from dille.guarantees.decorators import guarantee

_ENDPOINT = "sklearn.model_selection.train_test_split"


@guarantee(
    guarantee_id="TTS-0001",
    api_endpoint=_ENDPOINT,
    applies_to=("*",),
    applies_not_to=("row_count", *INDEX_PROPERTIES),
)
def train_test_split_inherited_properties(context: GuaranteeCalculationContext):
    if context.output_idx is None or context.output_idx < 0:
        raise ValueError("A non-negative output_idx is required for a train_test_split result")
    input_idx = context.output_idx // 2
    kwargs = context.state.node_kwarg_resolver.get(context.node)
    input_data = kwargs.get(keyword="arrays")[input_idx]
    return inherit_property_from_node(context, input_data)


@guarantee(
    guarantee_id="TTS-0002",
    api_endpoint=_ENDPOINT,
    applies_to=("row_count",),
)
def train_test_split_row_count(context: GuaranteeCalculationContext) -> int:
    kwargs = context.state.node_kwarg_resolver.get(context.node)
    test_size = kwargs.get_const(keyword="test_size")
    if test_size is None:
        test_size = 0.25
    kwargs = context.state.node_kwarg_resolver.get(context.node)
    train_size = kwargs.get_const(keyword="train_size")
    if train_size is None:
        train_size = 1.0 - test_size
    if context.output_idx is None or context.output_idx < 0:
        raise ValueError("A non-negative output_idx is required when requesting train_test_split row_count")
    input_idx = context.output_idx // 2
    is_train = context.output_idx % 2 == 0
    kwargs = context.state.node_kwarg_resolver.get(context.node)
    source_data = kwargs.get(keyword="arrays")[input_idx]
    source_rows = context.state.property_resolver.get_property(node=source_data, property="row_count", with_any_column=True)
    split_size = train_size if is_train else test_size
    return int(numpy.ceil(source_rows * split_size))


@guarantee(
    guarantee_id="TTS-0003",
    api_endpoint=_ENDPOINT,
    applies_to=INDEX_PROPERTIES,
)
def train_test_split_index(context: GuaranteeCalculationContext) -> Any:
    """
    Every split of an input is a subset of its rows, with their index entries (or an array, for an array input). The
    train and test splits are different subsets, so they are not equal (see `SubsetOf`).
    """
    if context.output_idx is None or context.output_idx < 0:
        raise ValueError("A non-negative output_idx is required for a train_test_split result")
    input_idx = context.output_idx // 2
    kwargs = context.state.node_kwarg_resolver.get(context.node)
    data = kwargs.get(keyword="arrays")[input_idx]
    index_property = subset_index_property(context, data=data)
    return index_property


def inherit_property_from_node(context: GuaranteeCalculationContext, input_data: nodes.NodeNG):
    return context.state.property_resolver.get_property(
        node=input_data,
        property=context.property_name,
        column_name=context.target_column,
    )
