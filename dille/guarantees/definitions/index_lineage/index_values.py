"""
Resolves the entries of the index of a frame from its `index_lineage`, for operations that turn the index into a column
(e.g., `reset_index`). `SameAs` does not record the entries, so they are traced back to the call that created the
index: a file reader or `set_index` with a unique key, or a constructor with a literal index.
"""

from collections.abc import Hashable
from typing import Any

import astroid.nodes as nodes

from dille.guarantees.calculator import GuaranteeCalculationContext
from dille.guarantees.calculators.index_lineage import (
    IndexLineage,
    IndexOrigin,
    Range,
    SameAs,
    TrackedIndex,
    calculate_node_property,
)
from dille.guarantees.definitions.index_lineage.pandas_methods import get_set_index_key
from dille.guarantees.definitions.index_lineage.sources import get_file_index_key, get_literal_index_entries
from dille.guarantees.definitions.pandas.core.frame.DataFrame.util import DATAFRAME_ENDPOINTS, get_method_endpoints
from dille.guarantees.definitions.pandas.core.series.Series.util import SERIES_ENDPOINTS
from dille.guarantees.guarantee_not_implemented_error import GuaranteeNotImplementedError
from dille.guarantees.non_derivable_guarantee import GuaranteeNotDerivableError
from dille.guarantees.util import get_value_counts_dict

_FILE_READER_ENDPOINTS = ("pandas.read_csv", "pandas.read_excel")
_SET_INDEX_ENDPOINTS = get_method_endpoints(method="set_index")
_CONSTRUCTOR_ENDPOINTS = (*DATAFRAME_ENDPOINTS, *SERIES_ENDPOINTS)


def calculate_index_statistic(context: GuaranteeCalculationContext, *, lineage: IndexLineage, row_count: int | None) -> Any:
    """
    Calculates `nunique`, `value_counts`, `hasna`, or `dtype` of the entries of the index of a frame with the given
    lineage and number of rows. The entries of a tracked index are unique and never missing, so `nunique` is its number of
    rows and `hasna` is `False`. The entries of an unknown subset of an index are not derivable.
    """
    property_name = context.property_name
    if property_name == "dtype" and isinstance(lineage, Range):
        # A default index holds 64-bit integers.
        return "int64"
    if property_name == "dtype":
        raise GuaranteeNotImplementedError("The dtype of an index other than a default index is not resolved")
    if not isinstance(lineage, TrackedIndex):
        raise GuaranteeNotDerivableError(context, reason="The index is not tracked, so its entries may repeat or be missing")
    if property_name == "hasna":
        # A tracked index has no missing entries.
        return False
    if property_name == "nunique" and isinstance(lineage, Range):
        nunique = lineage.length
        return nunique
    if property_name == "nunique" and row_count is None:
        raise GuaranteeNotDerivableError(context, reason="The number of index entries is not known")
    if property_name == "nunique":
        return row_count
    if isinstance(lineage, Range):
        value_counts = {entry: 1 for entry in range(lineage.length)}
        return value_counts
    if isinstance(lineage, SameAs):
        value_counts = get_index_value_counts(context, origin=lineage.origin)
        return value_counts
    raise GuaranteeNotDerivableError(context, reason="The index is an unknown subset of another index")


def get_index_value_counts(context: GuaranteeCalculationContext, *, origin: IndexOrigin) -> dict[Hashable, int]:
    """
    Resolves the `value_counts` of the entries of the index that the call at `origin` created: the values of the key
    column that a file reader or `set_index` made the index, or the literal index of a constructor. Every entry occurs
    once.
    """
    node = origin.node
    if not isinstance(node, nodes.Call):
        raise GuaranteeNotImplementedError("The index of a subscript is not traced back")
    endpoint = context.state.call_name_resolver.resolve(node)
    if endpoint in _FILE_READER_ENDPOINTS:
        key = get_file_index_key(context, node=node, output_idx=origin.output_idx)
        value_counts = calculate_node_property(
            context, node=node, output_idx=origin.output_idx, property_name="value_counts", target_column=key
        )
        entry_counts = dict(value_counts)
        return entry_counts
    if endpoint in _SET_INDEX_ENDPOINTS:
        key = get_set_index_key(context, node=node)
        kwargs = context.state.node_kwarg_resolver.get(node)
        frame = kwargs.get(keyword="self", obj_type=nodes.NodeNG)
        entry_counts = get_value_counts_dict(context, node=frame, column=key)
        return entry_counts
    if endpoint in _CONSTRUCTOR_ENDPOINTS:
        entries = get_literal_index_entries(context, node=node)
        if entries is None:
            raise GuaranteeNotImplementedError("The index of this constructor is not literal")
        entry_counts = {entry: 1 for entry in entries}
        return entry_counts
    raise GuaranteeNotImplementedError(f"The index created by {endpoint} is not traced back")
