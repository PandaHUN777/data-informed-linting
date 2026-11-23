import re
from collections.abc import Hashable
from typing import Any

import astroid.nodes as nodes

from dille.astroid_tools.kwargs.enriched_kwargs import EnrichedKwargs
from dille.astroid_tools.kwargs.util import argument_equals, is_given
from dille.astroid_tools.static_values import resolve_static_value
from dille.guarantees.calculator import GuaranteeCalculationContext
from dille.guarantees.calculators.index_lineage import INDEX_NAME, INDEX_PROPERTIES, SameAs, Unknown, get_origin
from dille.guarantees.calculators.index_lineage_helpers import fresh_index_property, get_result_name, is_unique_column
from dille.guarantees.calculators.shadow import calculate_properties_with_shadow
from dille.guarantees.decorators import guarantee
from dille.guarantees.guarantee_not_implemented_error import GuaranteeNotImplementedError

# pandas labels a column without a header `Unnamed: <position>`, but names an index made of it `None`. A header that
# literally reads `Unnamed: 0` cannot be told apart from a missing one in the loaded data.
_UNNAMED_COLUMN_PATTERN = re.compile(r"Unnamed: \d+")


@guarantee(
    guarantee_id="PRC-0001",
    api_endpoint="pandas.read_csv",
    applies_to=("*",),
    applies_not_to=("is_nd_array", *INDEX_PROPERTIES),
)
def read_csv_shadow_properties(context: GuaranteeCalculationContext) -> Any:
    return calculate_properties_with_shadow(context)


@guarantee(
    guarantee_id="PRC-0002",
    api_endpoint="pandas.read_csv",
    applies_to=("is_nd_array",),
)
def read_csv_is_nd_array(context: GuaranteeCalculationContext) -> bool:
    """`pandas.read_csv` always returns a DataFrame. This needs no shadow calculation, so precomputed files need not
    contain it."""
    return False


@guarantee(
    guarantee_id="PRC-0003",
    api_endpoint="pandas.read_csv",
    applies_to=INDEX_PROPERTIES,
)
def read_csv_index(context: GuaranteeCalculationContext) -> Any:
    """
    The index follows from `index_col` (see `calculate_file_index_property`). With `chunksize` or `iterator`, the result
    is a reader of chunks rather than a frame, whose index is unknown.
    """
    kwargs = context.state.node_kwarg_resolver.get(context.node)
    returns_reader = _returns_reader(kwargs)
    if returns_reader and context.property_name == INDEX_NAME:
        raise ValueError("A reader of chunks has no index")
    if returns_reader:
        lineage = Unknown()
        return lineage
    index_property = calculate_file_index_property(context)
    return index_property


def calculate_file_index_property(context: GuaranteeCalculationContext) -> Any:
    """
    Calculates the `index_lineage` or `index_name` of a frame that a file reader (e.g., `pandas.read_excel`) reads. A
    file is read with a new default index, one entry per row, unless `index_col` makes a column the index. Such a key
    gives a tracked index of its own if it is provably unique and never missing (see `is_unique_column`); otherwise, the
    index is unknown. Several key columns, whose joint uniqueness is not known, are not resolved.

    NOTE: The data loaders read the file without `index_col`, so the key column remains in the loaded data at its
    position in the file. Its properties, and the column label of a key given by position, are resolved from that data.
    """
    key = get_file_index_key(context, node=context.node, output_idx=context.output_idx)
    if key is None:
        index_property = fresh_index_property(context)
        return index_property
    if context.property_name == INDEX_NAME:
        name = _get_key_name(key)
        return name
    output = get_result_name(context.node, output_idx=context.output_idx)
    is_unique = is_unique_column(context, frame=output, column=key)
    lineage = SameAs(origin=get_origin(context)) if is_unique else Unknown()
    return lineage


def get_file_index_key(context: GuaranteeCalculationContext, *, node: nodes.Call, output_idx: int | None) -> Hashable | None:
    """
    Resolves the column label of the key that `index_col` makes the index of a file reader `node`, or `None` if it keeps
    a default index. A key given by position is the column at that position in the loaded data.
    """
    kwargs = context.state.node_kwarg_resolver.get(node)
    if not is_given(kwargs, keyword="index_col"):
        # Without `index_col`, the file is read with a default index.
        return None
    index_col = resolve_static_value(context.state.data_tracer, node=kwargs.get_node(keyword="index_col"))
    if index_col is False:
        # `index_col=False` keeps a default index, also when the rows end with a delimiter.
        return None
    if isinstance(index_col, list | tuple) and len(index_col) != 1:
        raise GuaranteeNotImplementedError("The joint uniqueness of several key columns is not resolved")
    if isinstance(index_col, list | tuple):
        index_col = index_col[0]
    is_position = isinstance(index_col, int) and not isinstance(index_col, bool)
    if not is_position:
        key = index_col
        return key
    output = get_result_name(node, output_idx=output_idx)
    columns = context.state.property_resolver.get_property(node=output, property="columns")
    key = list(columns)[index_col]
    return key


def _returns_reader(kwargs: EnrichedKwargs) -> bool:
    if is_given(kwargs, keyword="chunksize"):
        # `chunksize` returns a reader.
        return True
    if not is_given(kwargs, keyword="iterator"):
        # Without `chunksize` or `iterator`, the whole file is read.
        return False
    is_iterator = not argument_equals(kwargs, keyword="iterator", expected=False)
    return is_iterator


def _get_key_name(key: Hashable) -> Hashable:
    is_unnamed = isinstance(key, str) and _UNNAMED_COLUMN_PATTERN.fullmatch(key) is not None
    if is_unnamed:
        raise GuaranteeNotImplementedError(f"An index made of column {key!r} is unnamed if the column has no header")
    return key
