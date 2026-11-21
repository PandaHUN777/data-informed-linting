"""Guarantees of the operations that create the row labels of a frame: file readers and the pandas constructors."""

import re
from collections.abc import Hashable
from typing import Any

import astroid.nodes as nodes

from dille.astroid_tools.kwargs.enriched_kwargs import EnrichedKwargs
from dille.astroid_tools.kwargs.util import is_given
from dille.astroid_tools.static_values import resolve_static_value
from dille.guarantees.calculator import GuaranteeCalculationContext
from dille.guarantees.calculators.index_lineage import (
    INDEX_NAME,
    INDEX_PROPERTIES,
    IndexLineage,
    NoLabels,
    Range,
    SameAs,
    Unknown,
    calculate_node_property,
    calculate_output_property,
    get_fresh_range,
    get_origin,
    is_index_attribute,
    is_unique_column,
    resolve_index_lineage,
    resolve_index_name,
)
from dille.guarantees.decorators import multi_guarantee
from dille.guarantees.definitions.pandas.core.frame.DataFrame.util import DATAFRAME_ENDPOINTS
from dille.guarantees.definitions.pandas.core.series.Series.util import SERIES_ENDPOINTS
from dille.guarantees.guarantee_not_implemented_error import GuaranteeNotImplementedError

_FILE_READER_ENDPOINTS = ("pandas.read_csv", "pandas.read_excel")
# pandas labels a column without a header `Unnamed: <position>`, but names an index made of it `None`. A header that
# literally reads `Unnamed: 0` cannot be told apart from a missing one in the loaded data.
_UNNAMED_COLUMN_PATTERN = re.compile(r"Unnamed: \d+")


@multi_guarantee(
    guarantee_id="IL-0001",
    api_endpoints=_FILE_READER_ENDPOINTS,
    applies_to=INDEX_PROPERTIES,
)
def read_file_index(context: GuaranteeCalculationContext) -> Any:
    """
    A file is read with a new default index, one label per row, unless `index_col` makes a column the index. Such a
    key gives a label set of its own if it is provably unique and complete; otherwise (e.g., several key columns, whose
    joint uniqueness is not known), the labels are unknown. With `chunksize` or `iterator`, the result is a reader
    rather than a frame.

    NOTE: The data loaders read the file without `index_col`, so the key column remains in the loaded data at its
    position in the file. Its properties, and the label of a key given by position, are resolved from that data.
    """
    kwargs = context.state.node_kwarg_resolver.get(context.node)
    returns_reader = _returns_reader(kwargs)
    if returns_reader and context.property_name == INDEX_NAME:
        raise ValueError("A reader of chunks has no index")
    if returns_reader:
        lineage = Unknown()
        return lineage
    key = get_file_index_key(context, node=context.node, output_idx=context.output_idx)
    if key is None:
        index_property = _fresh_file_index_property(context)
        return index_property
    if context.property_name == INDEX_NAME:
        name = _get_key_name(key)
        return name
    is_unique = is_unique_column(
        lambda property_name, column: calculate_output_property(context, property_name=property_name, target_column=column),
        column=key,
    )
    lineage = SameAs(origin=get_origin(context)) if is_unique else Unknown()
    return lineage


@multi_guarantee(
    guarantee_id="IL-0002",
    api_endpoints=DATAFRAME_ENDPOINTS,
    applies_to=INDEX_PROPERTIES,
)
def dataframe_constructor_index(context: GuaranteeCalculationContext) -> Any:
    """
    A DataFrame takes its labels from `index` when it is given: data with labels (a DataFrame or Series) is reindexed
    to them, and data without labels is labelled by them. Otherwise, it keeps the labels of data with labels, and gets a
    new default index for data without labels (an array, or literal rows or columns).
    """
    index_property = _calculate_constructor_index_property(context, is_series=False)
    return index_property


@multi_guarantee(
    guarantee_id="IL-0003",
    api_endpoints=SERIES_ENDPOINTS,
    applies_to=INDEX_PROPERTIES,
)
def series_constructor_index(context: GuaranteeCalculationContext) -> Any:
    """
    Like a DataFrame, a Series takes its labels from `index`, keeps the labels of a Series, and gets a new default index
    for data without labels (an array, a list, or a scalar, which gives a single row). A dict gives its keys as labels,
    which are not resolved.
    """
    index_property = _calculate_constructor_index_property(context, is_series=True)
    return index_property


def _returns_reader(kwargs: EnrichedKwargs) -> bool:
    reads_chunks = is_given(kwargs, keyword="chunksize")
    if reads_chunks:
        # `chunksize` returns a reader.
        return True
    if not is_given(kwargs, keyword="iterator"):
        # Without `chunksize` or `iterator`, the whole file is read.
        return False
    iterator = kwargs.get_value(keyword="iterator")
    is_iterator = not (isinstance(iterator, nodes.Const) and iterator.value is False)
    return is_iterator


def get_file_index_key(context: GuaranteeCalculationContext, *, node: nodes.Call, output_idx: int | None) -> Hashable | None:
    """
    Resolves the label of the column that `index_col` makes the index of a file reader `node`, or `None` if it keeps a
    default index. A key given by position is labelled after the column at that position in the loaded data.
    """
    kwargs = context.state.node_kwarg_resolver.get(node)
    if not is_given(kwargs, keyword="index_col"):
        # Without `index_col`, the file is read with a default index.
        return None
    index_col = resolve_static_value(context.state.data_tracer, node=kwargs.get_node(keyword="index_col"))
    if index_col is False:
        # `index_col=False` keeps a default index, also when the rows end with a delimiter.
        return None
    if isinstance(index_col, list | tuple):
        if len(index_col) != 1:
            raise GuaranteeNotImplementedError("The joint uniqueness of several key columns is not resolved")
        index_col = index_col[0]
    if not isinstance(index_col, int) or isinstance(index_col, bool):
        key = index_col
        return key
    columns = calculate_node_property(context, node=node, output_idx=output_idx, property_name="columns")
    key = list(columns)[index_col]
    return key


def _fresh_file_index_property(context: GuaranteeCalculationContext) -> Any:
    if context.property_name == INDEX_NAME:
        # A default index has no name.
        return None
    lineage = get_fresh_range(context)
    return lineage


def _get_key_name(key: Hashable) -> Hashable:
    is_unnamed = isinstance(key, str) and _UNNAMED_COLUMN_PATTERN.fullmatch(key) is not None
    if is_unnamed:
        raise GuaranteeNotImplementedError(f"An index made of column {key!r} is unnamed if the column has no header")
    return key


def _calculate_constructor_index_property(context: GuaranteeCalculationContext, *, is_series: bool) -> Any:
    kwargs = context.state.node_kwarg_resolver.get(context.node)
    if is_given(kwargs, keyword="index"):
        index_property = _calculate_index_argument_property(context, kwargs=kwargs)
        return index_property
    if not is_given(kwargs, keyword="data"):
        raise GuaranteeNotImplementedError("The labels of an empty frame are not resolved")
    data_value = kwargs.get_value(keyword="data")
    literal_length = _get_literal_length(data_value, is_series=is_series)
    if literal_length is not None and context.property_name == INDEX_NAME:
        # Literal data gets a default index, which has no name.
        return None
    if literal_length is not None:
        lineage = Range(length=literal_length)
        return lineage
    if isinstance(data_value, nodes.Const | nodes.Dict | nodes.Set):
        raise GuaranteeNotImplementedError("The labels of a scalar, a set, or a dict of data are not resolved")
    data = kwargs.get(keyword="data", obj_type=nodes.NodeNG)
    data_lineage = resolve_index_lineage(context, node=data)
    has_labels = not isinstance(data_lineage, NoLabels)
    if has_labels and context.property_name == INDEX_NAME:
        name = resolve_index_name(context, node=data)
        return name
    if has_labels:
        # Data with labels keeps them; unknown data may also be an array, but then its labels are unknown too.
        return data_lineage
    if context.property_name == INDEX_NAME:
        # Data without labels gets a default index, which has no name.
        return None
    lineage = get_fresh_range(context)
    return lineage


def _calculate_index_argument_property(context: GuaranteeCalculationContext, *, kwargs: EnrichedKwargs) -> Any:
    """
    The labels are those of `index`: the index of a traced frame (`X.index`), or a literal list of labels. pandas raises
    if their number differs from the number of rows of data without labels, and reindexes data with labels.
    """
    index_value = kwargs.get_value(keyword="index")
    if is_index_attribute(index_value) and context.property_name == INDEX_NAME:
        name = resolve_index_name(context, node=index_value.expr)
        return name
    if is_index_attribute(index_value):
        lineage = resolve_index_lineage(context, node=index_value.expr)
        return lineage
    if not isinstance(index_value, nodes.List | nodes.Tuple):
        raise GuaranteeNotImplementedError(f"The labels of `index={index_value.as_string()}` are not resolved")
    if context.property_name == INDEX_NAME:
        # A list of labels has no name.
        return None
    lineage = _get_literal_labels_lineage(context)
    return lineage


def get_literal_index_labels(context: GuaranteeCalculationContext, *, node: nodes.Call) -> list[Hashable] | None:
    """
    Resolves the literal `index` of a constructor `node` if its labels are unique and not missing, so that they form a
    label set. Returns `None` otherwise (e.g., for computed or duplicate labels).
    """
    kwargs = context.state.node_kwarg_resolver.get(node)
    if not is_given(kwargs, keyword="index"):
        # Without `index`, the labels are not literal.
        return None
    labels = kwargs.get_value(keyword="index")
    try:
        values = list(resolve_static_value(context.state.data_tracer, node=labels))
    except TypeError:
        # Computed labels are not literal.
        return None
    is_hashable = all(isinstance(value, Hashable) for value in values)
    if not is_hashable or len(set(values)) != len(values) or any(value is None or value != value for value in values):
        # Labels that are duplicated or missing do not form a label set.
        return None
    return values


def _get_literal_labels_lineage(context: GuaranteeCalculationContext) -> IndexLineage:
    """Literal labels are a label set if they are unique and not missing; they equal a default index if they count up."""
    values = get_literal_index_labels(context, node=context.node)
    if values is None:
        lineage = Unknown()
        return lineage
    counts_up = all(type(value) is int and value == position for position, value in enumerate(values))
    if counts_up:
        lineage = Range(length=len(values))
        return lineage
    lineage = SameAs(origin=get_origin(context))
    return lineage


def _get_literal_length(data: nodes.NodeNG, *, is_series: bool) -> int | None:
    """
    Returns the number of rows of literal data that gets a default index: a list or tuple (of literal rows, for a
    DataFrame), a scalar (for a Series), or a dict of literal columns of equal length (for a DataFrame). Other data
    (e.g., a list of Series, whose names become labels) returns `None`.
    """
    if is_series and isinstance(data, nodes.List | nodes.Tuple):
        length = len(data.elts)
        return length
    if is_series and isinstance(data, nodes.Const):
        # A scalar without an index gives a single row.
        return 1
    if is_series:
        # The keys of a dict, and the labels of other data, are not literal.
        return None
    if isinstance(data, nodes.List | nodes.Tuple):
        has_literal_rows = all(isinstance(row, nodes.Const | nodes.List | nodes.Tuple | nodes.Dict) for row in data.elts)
        length = len(data.elts) if has_literal_rows else None
        return length
    if not isinstance(data, nodes.Dict):
        # Only literal containers have a literal length.
        return None
    column_lengths = {len(column.elts) for _, column in data.items if isinstance(column, nodes.List | nodes.Tuple)}
    has_literal_columns = all(isinstance(column, nodes.List | nodes.Tuple) for _, column in data.items)
    if not has_literal_columns or len(column_lengths) != 1:
        # Columns of other types (e.g., Series) are aligned on their labels.
        return None
    length = column_lengths.pop()
    return length
