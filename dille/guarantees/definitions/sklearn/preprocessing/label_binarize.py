"""
Guarantees of `sklearn.preprocessing.label_binarize`, which encodes a label vector as one indicator column per class of
`classes`, in that order. Like a DataFrame of the resulting array, the columns are labelled by position (`0`, `1`, ...).
For a binary target (at most two distinct labels) with two classes, only the indicator of the second class is kept,
and a single class gives a single column of `neg_label`.
"""

from typing import Any

import astroid.nodes as nodes

from dille.guarantees.calculator import GuaranteeCalculationContext
from dille.guarantees.calculators.indicators import (
    IndicatorColumn,
    calculate_indicator_correlations,
    calculate_indicator_property,
    count_indicator,
    get_indicator_column,
)
from dille.guarantees.decorators import guarantee
from dille.guarantees.guarantee_not_implemented_error import GuaranteeNotImplementedError
from dille.guarantees.static_values import resolve_static_value
from dille.guarantees.util import get_value_counts_dict, select_target_columns

_ENDPOINT = "sklearn.preprocessing.label_binarize"
# The binarized labels are integers; only `nunique` and `hasna` are calculated, which do not depend on the dtype.
_OUTPUT_DTYPE = "int64"
BINARIZED_STRUCTURE_PROPERTIES = ("columns", "column_count", "row_count", "shape")
BINARIZED_STATISTICS = ("nunique", "hasna")


@guarantee(
    guarantee_id="LBZ-0001",
    api_endpoint=_ENDPOINT,
    applies_to=(*BINARIZED_STRUCTURE_PROPERTIES, *BINARIZED_STATISTICS, "spearman"),
)
def label_binarize_properties(context: GuaranteeCalculationContext) -> Any:
    """The columns follow from the required `classes` argument; their statistics from how often each class occurs."""
    kwargs = context.state.node_kwarg_resolver.get(context.node)
    labels = kwargs.get(keyword="y", obj_type=nodes.NodeNG)
    classes = resolve_static_value(context, node=kwargs.get_node(keyword="classes"))
    if not isinstance(classes, list | tuple):
        raise GuaranteeNotImplementedError(f"label_binarize guarantees require a list of classes, received {classes!r}")
    layout = build_binarized_layout(context, labels=labels, classes=list(classes))
    prop = calculate_binarized_property(context, labels=labels, layout=layout)
    return prop


def build_binarized_layout(
    context: GuaranteeCalculationContext, *, labels: nodes.NodeNG, classes: list[Any]
) -> list[IndicatorColumn]:
    """
    Mirrors `label_binarize` (scikit-learn 1.7): the type of target is binary when the labels hold at most two distinct
    values. Missing labels are rejected.
    """
    label_columns = context.state.property_resolver.get_property(node=labels, property="columns")
    if len(label_columns) != 1:
        raise GuaranteeNotImplementedError("Binarizing multilabel targets is not supported")
    source = label_columns[0]
    hasna = context.state.property_resolver.get_property(node=labels, property="hasna", column_name=source)
    if hasna:
        raise ValueError("Input y contains NaN")
    value_counts = get_value_counts_dict(context, node=labels, column=source)
    is_binary_target = len(value_counts) <= 2
    if is_binary_target and len(classes) == 1:
        # A single class gives a constant column of `neg_label`.
        layout = [IndicatorColumn(name=0, source=source, kind="indicator")]
        return layout
    if is_binary_target and len(classes) == 2:
        # Only the indicator of the last class is kept.
        layout = [IndicatorColumn(name=0, source=source, kind="indicator", values=(classes[-1],))]
        return layout
    layout = [
        IndicatorColumn(name=index, source=source, kind="indicator", values=(label,)) for index, label in enumerate(classes)
    ]
    return layout


def calculate_binarized_property(
    context: GuaranteeCalculationContext, *, labels: nodes.NodeNG, layout: list[IndicatorColumn]
) -> Any:
    """
    Calculates a property of a binarized label vector. The indicators are mutually exclusive, so their correlations
    follow from the class counts. `neg_label` and `pos_label` (which must be in increasing order) map every indicator
    by the same increasing affine function, which changes neither the number of values nor the correlations.
    """
    columns = [indicator.name for indicator in layout]
    if context.property_name == "columns":
        target_columns = select_target_columns(context, columns)
        return target_columns
    if context.property_name == "column_count":
        column_count = len(columns)
        return column_count
    row_count = context.state.property_resolver.get_property(node=labels, property="row_count")
    if context.property_name == "row_count":
        return row_count
    if context.property_name == "shape" and context.target_column is None:
        shape = (row_count, len(columns))
        return shape
    target = get_indicator_column(layout, name=context.target_column)
    if context.property_name == "shape":
        # Mirrors the `shape` shadow property, which reports the shape of the requested column.
        shape = (row_count,)
        return shape
    indicator_counts = {
        indicator.name: count_indicator(context, data=labels, indicator=indicator, row_count=row_count) for indicator in layout
    }
    if context.property_name == "spearman":
        correlation = calculate_indicator_correlations(indicator_counts, target=target.name, row_count=row_count)
        return correlation
    prop = calculate_indicator_property(
        context, indicator_count=indicator_counts[target.name], row_count=row_count, dtype=_OUTPUT_DTYPE
    )
    return prop
