from collections.abc import Sequence
from typing import Any

import astroid.nodes as nodes

from dille.astroid_tools.kwargs.util import argument_equals, is_given
from dille.guarantees.calculator import GuaranteeCalculationContext
from dille.guarantees.calculators.index_lineage import (
    INDEX_NAME,
    INDEX_PROPERTIES,
    Alignment,
    RowMapping,
    Unknown,
    align_indexes,
    get_origin,
    resolve_sized_index,
)
from dille.guarantees.calculators.index_lineage_helpers import (
    calculate_aligned_column_property,
    fresh_index_property,
    inherit_index_property,
)
from dille.guarantees.calculators.shadow_properties.annotations import COLUMN_STATISTIC_TAG
from dille.guarantees.calculators.shadow_properties.registry import load_shadow_properties
from dille.guarantees.calculators.subscript import is_series_subscript
from dille.guarantees.decorators import guarantee, non_derivable_guarantee
from dille.guarantees.definitions.pandas.core.index_util import get_joined_index_name, get_stacked_index_name
from dille.guarantees.guarantee_not_implemented_error import GuaranteeNotImplementedError
from dille.guarantees.non_derivable_guarantee import GuaranteeNotDerivableError
from dille.guarantees.util import select_target_columns
from dille.util.check_type import check_type

_ENDPOINT = "pandas.concat"
_AXIS_ALIASES = dict([(0, 0), ("index", 0), ("rows", 0), (1, 1), ("columns", 1)])
_SHADOW_PROPERTIES = load_shadow_properties()
_COLUMN_STATISTICS = tuple(name for name, prop in _SHADOW_PROPERTIES.items() if COLUMN_STATISTIC_TAG in prop.tags)
# The column statistics that an inner join along the columns keeps when it keeps every row; `hasna` is guaranteed
# separately, as it is also known when rows are removed from a column without missing values.
_ALIGNED_STATISTICS = tuple(name for name in _COLUMN_STATISTICS if name != "hasna")


@guarantee(
    guarantee_id="PD-0016",
    api_endpoint=_ENDPOINT,
    applies_to=("row_count", "shape"),
    precondition=lambda context: not _is_columnwise(context),
)
def concat_rows_shape(context: GuaranteeCalculationContext) -> Any:
    """Row-wise concatenation stacks all rows; the result's columns are the joined input columns."""
    inputs = _inputs(context)
    row_count = 0
    for item in inputs:
        item_row_count = context.state.property_resolver.get_property(node=item, property="row_count")
        row_count += item_row_count
    if context.property_name == "row_count":
        return row_count
    joined_columns = _joined_columns(context, inputs)
    shape = (row_count, len(joined_columns))
    return shape


@guarantee(
    guarantee_id="PD-0017",
    api_endpoint=_ENDPOINT,
    applies_to=("columns", "column_count"),
)
def concat_columns(context: GuaranteeCalculationContext) -> Any:
    inputs = _inputs(context)
    concatenates_columns = _is_columnwise(context)
    if concatenates_columns:
        columns = _appended_columns(context, inputs)
    else:
        columns = _joined_columns(context, inputs)
    if context.property_name == "column_count":
        column_count = len(columns)
        return column_count
    target_columns = select_target_columns(context, columns)
    return target_columns


@guarantee(
    guarantee_id="PD-0019",
    api_endpoint=_ENDPOINT,
    applies_to=("value_counts", "nunique"),
    precondition=lambda context: not _is_columnwise_inner_join(context),
)
def concat_value_counts(context: GuaranteeCalculationContext) -> Any:
    """
    Row-wise concatenation stacks the values of a column, so its value counts are summed over the inputs that contain
    it (the missing values of the others are not counted). Column-wise concatenation with an outer join keeps every row
    of every input exactly once (pandas raises otherwise), so a column keeps the values of the input it comes from.
    """
    inputs = _inputs(context)
    concatenates_columns = _is_columnwise(context)
    if concatenates_columns:
        owner, source_column = _get_column_source(context, inputs)
        prop = context.state.property_resolver.get_property(
            node=owner, property=context.property_name, column_name=source_column
        )
        return prop
    value_counts = _stacked_value_counts(context, inputs)
    if context.property_name == "nunique":
        nunique = sum(1 for count in value_counts.values() if count > 0)
        return nunique
    return value_counts


@guarantee(
    guarantee_id="PD-0020",
    api_endpoint=_ENDPOINT,
    applies_to=_ALIGNED_STATISTICS,
    precondition=lambda context: _is_columnwise_inner_join(context),
)
def concat_columnwise_inner_join_statistics(context: GuaranteeCalculationContext) -> Any:
    """
    An inner join along the columns keeps the index entries that all inputs share. If these are all entries of the input
    that holds the column (e.g., because the other inputs have the same index, see `index_lineage`), the column is
    unchanged. Otherwise, which rows remain is not known.
    """
    item, source_column, mapping = _get_target_source(context)
    # Every row of an inner join comes from every input, so the column is unchanged if every row of its input remains.
    if mapping.is_injective is not True:
        raise GuaranteeNotDerivableError(
            context, reason="An inner join along the columns removes the rows whose index entries are missing from any input"
        )
    prop = context.state.property_resolver.get_property(node=item, property=context.property_name, column_name=source_column)
    return prop


@guarantee(
    guarantee_id="PD-0021",
    api_endpoint=_ENDPOINT,
    applies_to=("row_count", "shape"),
    precondition=lambda context: _is_columnwise(context),
)
def concat_columnwise_rows(context: GuaranteeCalculationContext) -> Any:
    """
    Column-wise concatenation aligns the rows of the inputs on their indexes. An outer join keeps the index of an input
    that contains the indexes of every other input, and an inner join keeps that of an input that every other input
    contains (see `index_lineage`). Otherwise, how many rows the inputs have in common is not known.
    """
    inputs = _inputs(context)
    alignment = _get_columnwise_alignment(context, objects=inputs)
    if alignment.row_count is None:
        raise GuaranteeNotDerivableError(
            context,
            reason="Column-wise concatenation aligns the rows of the inputs on indexes that are not known to be related",
        )
    row_count = alignment.row_count
    if context.property_name == "row_count":
        return row_count
    columns = _appended_columns(context, inputs)
    shape = (row_count, len(columns))
    return shape


@guarantee(
    guarantee_id="PD-0028",
    api_endpoint=_ENDPOINT,
    applies_to=("hasna",),
)
def concat_hasna(context: GuaranteeCalculationContext) -> bool:
    """
    Row-wise concatenation stacks the rows, so a column has missing values if it has them in any input that contains it,
    or if an outer join adds it to an input with rows that lacks it. Column-wise concatenation aligns the rows on their
    indexes: an outer join keeps every row of every input and adds missing values for the entries that an input lacks, and
    an inner join removes rows (see `index_lineage`).
    """
    concatenates_columns = _is_columnwise(context)
    if not concatenates_columns:
        hasna = _stacked_hasna(context)
        return hasna
    item, source_column, mapping = _get_target_source(context)
    hasna = calculate_aligned_column_property(context, data=item, column=source_column, mapping=mapping)
    return hasna


@non_derivable_guarantee(
    guarantee_id="PD-0029",
    api_endpoint=_ENDPOINT,
    applies_to=("spearman",),
    reason="Correlations over stacked or side-by-side inputs depend on how the rows of the inputs are jointly distributed",
)
def concat_spearman() -> None:
    """
    Stacking pairs the values of different inputs in the same columns, and placing inputs side by side pairs the rows of
    different inputs by index; even inputs with the same index can hold unrelated rows under the same entry.
    """


@guarantee(
    guarantee_id="PD-0022",
    api_endpoint=_ENDPOINT,
    applies_to=("is_nd_array",),
)
def concat_is_nd_array(context: GuaranteeCalculationContext) -> bool:
    # `pandas.concat` of DataFrames always returns a DataFrame.
    return False


@guarantee(
    guarantee_id="PD-0026",
    api_endpoint=_ENDPOINT,
    applies_to=INDEX_PROPERTIES,
)
def concat_index(context: GuaranteeCalculationContext) -> Any:
    """
    Row-wise concatenation stacks the indexes of the inputs, whose entries may repeat, unless `ignore_index` replaces
    them by a default index; a single input keeps its index. Column-wise concatenation aligns the rows of the inputs on
    their indexes (`ignore_index` only relabels the columns). The index keeps a name that all inputs share; names that
    differ are dropped (row-wise), or depend on the order of the index entries (column-wise).
    """
    kwargs = context.state.node_kwarg_resolver.get(context.node)
    objects = _get_concatenated_objects(context)
    concatenates_columns = _is_columnwise(context)
    if is_given(kwargs, keyword="keys") and not concatenates_columns:
        raise GuaranteeNotImplementedError("Row-wise concatenation with keys creates a MultiIndex")
    if not concatenates_columns and argument_equals(kwargs, keyword="ignore_index", expected=True):
        index_property = fresh_index_property(context)
        return index_property
    if len(objects) == 1:
        index_property = inherit_index_property(context, data=objects[0])
        return index_property
    if context.property_name == INDEX_NAME and concatenates_columns:
        name = get_joined_index_name(context, frames=objects, description="column-wise concatenation")
        return name
    if context.property_name == INDEX_NAME:
        name = get_stacked_index_name(context, frames=objects)
        return name
    if not concatenates_columns:
        # Stacked index entries may repeat.
        lineage = Unknown()
        return lineage
    alignment = _get_columnwise_alignment(context, objects=objects)
    lineage = alignment.lineage
    return lineage


def _get_concatenated_objects(context: GuaranteeCalculationContext) -> list[nodes.NodeNG]:
    """Returns the frames (or Series) that `pandas.concat` concatenates, which must be given as a literal list."""
    kwargs = context.state.node_kwarg_resolver.get(context.node)
    objects = kwargs.get_value(keyword="objs")
    objects = check_type(objects, (nodes.List, nodes.Tuple))
    object_nodes = list(objects.elts)
    return object_nodes


def _get_columnwise_alignment(context: GuaranteeCalculationContext, *, objects: Sequence[nodes.NodeNG]) -> Alignment:
    """
    Aligns the rows of column-wise concatenation, an outer or inner join of the indexes of the inputs. pandas raises if
    an input with duplicate index entries must be aligned, so an outer join keeps every row of every input exactly once,
    and every row of an inner join comes from every input, even if their indexes are not known to be related.
    """
    kwargs = context.state.node_kwarg_resolver.get(context.node)
    join = kwargs.get_const(keyword="join")
    indexes = [resolve_sized_index(context, node=item) for item in objects]
    alignment = align_indexes(indexes, how=join, origin=get_origin(context))
    concatenated_inputs = list()
    for mapping in alignment.inputs:
        is_injective = True if join == "outer" else mapping.is_injective
        is_surjective = True if join == "inner" else mapping.is_surjective
        concatenated_mapping = RowMapping(is_injective=is_injective, is_surjective=is_surjective)
        concatenated_inputs.append(concatenated_mapping)
    concatenated_alignment = Alignment(
        lineage=alignment.lineage, row_count=alignment.row_count, inputs=tuple(concatenated_inputs)
    )
    return concatenated_alignment


def _get_target_source(context: GuaranteeCalculationContext) -> tuple[nodes.NodeNG, Any, RowMapping]:
    """
    Finds the input of column-wise concatenation that holds the target column, its label there, and how its rows map to
    the rows of the result.
    """
    inputs = _inputs(context)
    item, source_column = _get_column_source(context, inputs)
    alignment = _get_columnwise_alignment(context, objects=inputs)
    position = next(idx for idx, other in enumerate(inputs) if other is item)
    mapping = alignment.inputs[position]
    source = (item, source_column, mapping)
    return source


def _stacked_hasna(context: GuaranteeCalculationContext) -> bool:
    inputs = _inputs(context)
    joined_columns = _joined_columns(context, inputs)
    if context.target_column not in joined_columns:
        raise KeyError(f"Column {context.target_column!r} is not part of the concatenated result")
    input_columns = _input_columns(context, inputs)
    lacking_inputs = list()
    for item, columns in zip(inputs, input_columns):
        if context.target_column not in columns:
            lacking_inputs.append(item)
            continue
        item_hasna = context.state.property_resolver.get_property(
            node=item, property="hasna", column_name=context.target_column
        )
        if item_hasna:
            # The missing values of an input remain.
            return True
    for item in lacking_inputs:
        row_count = context.state.property_resolver.get_property(node=item, property="row_count")
        if row_count > 0:
            # An outer join fills the column with missing values in the rows of an input that lacks it.
            return True
    # No input adds missing values to the column.
    return False


def _is_columnwise_inner_join(context: GuaranteeCalculationContext) -> bool:
    concatenates_columns = _is_columnwise(context)
    if not concatenates_columns:
        # Row-wise concatenation keeps every row, whatever the join.
        return False
    kwargs = context.state.node_kwarg_resolver.get(context.node)
    join = kwargs.get_const(keyword="join")
    is_inner_join = join == "inner"
    return is_inner_join


def _is_columnwise(context: GuaranteeCalculationContext) -> bool:
    axis = _concatenation_axis(context)
    concatenates_columns = axis == 1
    return concatenates_columns


def _concatenation_axis(context: GuaranteeCalculationContext) -> int:
    kwargs = context.state.node_kwarg_resolver.get(context.node)
    axis = kwargs.get_const(keyword="axis")
    if axis not in _AXIS_ALIASES:
        raise ValueError(f"pandas.concat has no axis {axis!r}")
    normalized_axis = _AXIS_ALIASES[axis]
    return normalized_axis


def _inputs(context: GuaranteeCalculationContext) -> list[nodes.NodeNG]:
    kwargs = context.state.node_kwarg_resolver.get(context.node)
    inputs = kwargs.get_value(keyword="objs")
    inputs = check_type(inputs, (nodes.List, nodes.Tuple))
    input_nodes = inputs.elts
    for item in input_nodes:
        is_dataframe = _is_dataframe(context, item=item)
        if not is_dataframe:
            raise GuaranteeNotImplementedError("pandas.concat guarantees support only DataFrame inputs")
    return input_nodes


def _is_dataframe(context: GuaranteeCalculationContext, *, item: nodes.NodeNG) -> bool:
    shape = context.state.property_resolver.get_property(node=item, property="shape")
    if len(shape) != 2:
        # Only two-dimensional data can be a DataFrame.
        return False
    is_series = is_series_subscript(context, node=item)
    is_dataframe = not is_series
    return is_dataframe


def _get_column_source(context: GuaranteeCalculationContext, inputs: Sequence[nodes.NodeNG]) -> tuple[nodes.NodeNG, Any]:
    """Finds the input of column-wise concatenation that holds the target column, and its label in that input."""
    columns = _appended_columns(context, inputs)
    if context.target_column not in columns:
        raise KeyError(f"Column {context.target_column!r} is not part of the concatenated result")
    input_columns = _input_columns(context, inputs)
    sources = [(item, column) for item, item_columns in zip(inputs, input_columns) for column in item_columns]
    column_index = columns.index(context.target_column)
    source = sources[column_index]
    return source


def _stacked_value_counts(context: GuaranteeCalculationContext, inputs: Sequence[nodes.NodeNG]) -> dict[Any, int]:
    """Sums the value counts of the target column over the inputs of row-wise concatenation that contain it."""
    joined_columns = _joined_columns(context, inputs)
    if context.target_column not in joined_columns:
        raise KeyError(f"Column {context.target_column!r} is not part of the concatenated result")
    input_columns = _input_columns(context, inputs)
    value_counts = dict()
    for item, columns in zip(inputs, input_columns):
        if context.target_column not in columns:
            continue
        dtype = context.state.property_resolver.get_property(node=item, property="dtype", column_name=context.target_column)
        dtype_name = str(dtype)
        if dtype_name == "category":
            raise GuaranteeNotImplementedError(
                "Categorical value counts include unused categories, and concatenation can change the categories"
            )
        item_value_counts = context.state.property_resolver.get_property(
            node=item, property="value_counts", column_name=context.target_column
        )
        for value, count in item_value_counts.items():
            value_counts[value] = value_counts.get(value, 0) + count
    # Keeps the descending-count order of `Series.value_counts`; `sorted` is stable, so ties keep their order.
    sorted_items = sorted(value_counts.items(), key=lambda item: item[1], reverse=True)
    sorted_value_counts = dict(sorted_items)
    return sorted_value_counts


def _joined_columns(context: GuaranteeCalculationContext, inputs: Sequence[nodes.NodeNG]) -> list[Any]:
    """Calculates the column labels of row-wise concatenation, which joins the input columns."""
    input_columns = _input_columns(context, inputs)
    kwargs = context.state.node_kwarg_resolver.get(context.node)
    join = kwargs.get_const(keyword="join")
    if join == "outer":
        joined_columns = list()
        for columns in input_columns:
            for column in columns:
                if column not in joined_columns:
                    joined_columns.append(column)
    elif join == "inner":
        first_columns = input_columns[0]
        joined_columns = [column for column in first_columns if all(column in columns for columns in input_columns)]
    else:
        raise ValueError(f"pandas.concat only supports an inner or outer join, received {join!r}")
    sort = kwargs.get_const(keyword="sort")
    if sort:
        joined_columns = sorted(joined_columns)
    return joined_columns


def _appended_columns(context: GuaranteeCalculationContext, inputs: Sequence[nodes.NodeNG]) -> list[Any]:
    """
    Calculates the column labels of column-wise concatenation, which appends the input columns. With `ignore_index`,
    pandas labels the columns by position instead.
    """
    kwargs = context.state.node_kwarg_resolver.get(context.node)
    has_default_keys = kwargs.is_default_kwarg(keyword="keys")
    if not has_default_keys:
        raise GuaranteeNotImplementedError("pandas.concat with keys creates hierarchical column labels")
    input_columns = _input_columns(context, inputs)
    appended_columns = list()
    for columns in input_columns:
        appended_columns.extend(columns)
    ignore_index = kwargs.get_const(keyword="ignore_index")
    if ignore_index:
        positional_columns = list(range(len(appended_columns)))
        return positional_columns
    if len(set(appended_columns)) != len(appended_columns):
        raise GuaranteeNotImplementedError("pandas.concat guarantees do not support duplicate column labels")
    return appended_columns


def _input_columns(context: GuaranteeCalculationContext, inputs: Sequence[nodes.NodeNG]) -> list[list[Any]]:
    input_columns = list()
    for item in inputs:
        item_columns = context.state.property_resolver.get_property(node=item, property="columns")
        columns = list(item_columns)
        if len(set(columns)) != len(columns):
            raise GuaranteeNotImplementedError("pandas.concat guarantees do not support duplicate column labels")
        input_columns.append(columns)
    return input_columns
