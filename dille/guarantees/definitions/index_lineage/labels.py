"""
Resolves the values of the labels of a frame from its `index_lineage`, for operations that turn the labels into values
(e.g., `reset_index`). `SameAs` does not record the values, so they are traced back to the call that created the
labels: a file reader or `set_index` with a unique key, or a constructor with literal labels.
"""

from collections.abc import Hashable
from typing import Any

import astroid.nodes as nodes

from dille.guarantees.calculator import GuaranteeCalculationContext
from dille.guarantees.calculators.index_lineage import (
    IndexLineage,
    LabelOrigin,
    Range,
    SameAs,
    calculate_node_property,
    is_label_set,
)
from dille.guarantees.definitions.index_lineage.pandas_methods import get_set_index_key
from dille.guarantees.definitions.index_lineage.sources import get_file_index_key, get_literal_index_labels
from dille.guarantees.definitions.pandas.core.frame.DataFrame.util import DATAFRAME_ENDPOINTS, get_method_endpoints
from dille.guarantees.definitions.pandas.core.series.Series.util import SERIES_ENDPOINTS
from dille.guarantees.guarantee_not_implemented_error import GuaranteeNotImplementedError
from dille.guarantees.non_derivable_guarantee import GuaranteeNotDerivableError
from dille.guarantees.util import get_value_counts_dict

_FILE_READER_ENDPOINTS = ("pandas.read_csv", "pandas.read_excel")
_SET_INDEX_ENDPOINTS = get_method_endpoints(method="set_index")
_CONSTRUCTOR_ENDPOINTS = (*DATAFRAME_ENDPOINTS, *SERIES_ENDPOINTS)


def calculate_label_statistic(context: GuaranteeCalculationContext, *, lineage: IndexLineage, row_count: int | None) -> Any:
    """
    Calculates `nunique`, `value_counts`, `hasna`, or `dtype` of the labels of a frame with the given lineage and number
    of rows. A label set is unique and complete, so `nunique` is its number of rows and `hasna` is `False`. The values of
    an unknown subset of labels are not derivable.
    """
    property_name = context.property_name
    if property_name == "dtype" and isinstance(lineage, Range):
        # A default index holds 64-bit integers.
        return "int64"
    if property_name == "dtype":
        raise GuaranteeNotImplementedError("The dtype of labels other than a default index is not resolved")
    if not is_label_set(lineage):
        raise GuaranteeNotDerivableError(context, reason="The labels are unknown, so they may repeat or be missing")
    if property_name == "hasna":
        # A label set has no missing labels.
        return False
    if property_name == "nunique" and isinstance(lineage, Range):
        nunique = lineage.length
        return nunique
    if property_name == "nunique" and row_count is None:
        raise GuaranteeNotDerivableError(context, reason="The number of labels is not known")
    if property_name == "nunique":
        return row_count
    if isinstance(lineage, Range):
        value_counts = {label: 1 for label in range(lineage.length)}
        return value_counts
    if isinstance(lineage, SameAs):
        value_counts = get_label_value_counts(context, origin=lineage.origin)
        return value_counts
    raise GuaranteeNotDerivableError(context, reason="The labels are an unknown subset of other labels")


def get_label_value_counts(context: GuaranteeCalculationContext, *, origin: LabelOrigin) -> dict[Hashable, int]:
    """
    Resolves the `value_counts` of the labels that the call at `origin` created: the values of the key column that a
    file reader or `set_index` made the index, or the literal labels of a constructor. Every label occurs once.
    """
    node = origin.node
    if not isinstance(node, nodes.Call):
        raise GuaranteeNotImplementedError("The labels of a subscript are not traced back")
    endpoint = context.state.call_name_resolver.resolve(node)
    if endpoint in _FILE_READER_ENDPOINTS:
        key = get_file_index_key(context, node=node, output_idx=origin.output_idx)
        value_counts = calculate_node_property(
            context, node=node, output_idx=origin.output_idx, property_name="value_counts", target_column=key
        )
        label_counts = dict(value_counts)
        return label_counts
    if endpoint in _SET_INDEX_ENDPOINTS:
        key = get_set_index_key(context, node=node)
        kwargs = context.state.node_kwarg_resolver.get(node)
        frame = kwargs.get(keyword="self", obj_type=nodes.NodeNG)
        label_counts = get_value_counts_dict(context, node=frame, column=key)
        return label_counts
    if endpoint in _CONSTRUCTOR_ENDPOINTS:
        labels = get_literal_index_labels(context, node=node)
        if labels is None:
            raise GuaranteeNotImplementedError("The labels of this constructor are not literal")
        label_counts = {label: 1 for label in labels}
        return label_counts
    raise GuaranteeNotImplementedError(f"The labels created by {endpoint} are not traced back")
