"""
The `index_lineage` property records how the index of a frame (the identifiers of its rows) relates to the indexes of
other frames. It describes the *set* of index entries: not their order, and not their values. Operations that pair rows
by index (e.g., `DataFrame.join`, column-wise `pandas.concat`, or `DataFrame.align`) can only be derived when the indexes
of their inputs are provably related, which this property establishes.

NOTE: pandas calls the entries of an index (like the names of columns) *labels*. Dille deliberately speaks of the index
and its entries instead, to keep them apart from the labels of features (the column names, e.g., `df["my_feature"]`)
and from the labels that a model learns (`y`).

The values of the property are:

- `Range(n)`: the entries `0, ..., n-1` of a default index, which are fully known (e.g., after `pandas.read_csv`).
- `SameAs(origin)`: the index of the frame created at `origin`, whose entries are not known (e.g., after `set_index` on a
  unique key).
- `SubsetOf(parent, origin)`: an unknown subset of the entries of the `parent` index, namely the index of the frame
  created at `origin` (e.g., after `dropna`). Its size is the frame's `row_count`. The origin tells different subsets of
  the same parent apart (e.g., the train and the test split), which are not equal.
- `Unknown()`: an index that is not tracked, which may have duplicate or missing entries.
- `NoIndex()`: no index at all; the rows only have positions, as in NumPy arrays and sparse matrices.

`Range`, `SameAs`, and `SubsetOf` are tracked indexes (see `TrackedIndex`): Dille knows which entries they have relative
to other tracked indexes, and their entries are unique and never missing. pandas aligns two frames with equal tracked
indexes row for row, without introducing missing values. Sharing an index does not make correlations between the frames
derivable, though, as the same entry can identify unrelated rows in each frame.

The `index_name` property records the name of the index (`None` if it is unnamed), which `reset_index` uses to name the
inserted column. It is a separate property, as most operations that keep the index also keep its name, but some change
only one of them (e.g., `rename_axis` renames the index without changing its entries).

Resolve both properties of an input through `resolve_index_lineage` and `resolve_index_name`, as they account for
in-place mutations of the index (e.g., `df.index = ...`), which are not traced. `resolve_index_lineage` never raises:
anything that cannot be resolved is `Unknown`, so the guarantees that compare indexes fall back to their non-derivable
behaviour.
"""

import logging
from collections.abc import Callable, Hashable, Sequence
from dataclasses import dataclass
from typing import Any

import astroid.nodes as nodes

from dille.astroid_tools.node_timestamp import get_root_timestamp
from dille.astroid_tools.node_to_string import node_to_string
from dille.guarantees.calculator import GuaranteeCalculationContext, GuaranteeRequest
from dille.guarantees.guarantee_not_implemented_error import GuaranteeNotImplementedError
from dille.guarantees.non_derivable_guarantee import GuaranteeNotDerivableError
from dille.util.check_type import check_type

logger = logging.getLogger(__name__)

INDEX_LINEAGE = "index_lineage"
INDEX_NAME = "index_name"
# The frame-level properties that describe the index. Guarantees that apply to every property (`"*"`) must exclude them,
# as inheriting the index from an arbitrary input is rarely correct.
INDEX_PROPERTIES = (INDEX_LINEAGE, INDEX_NAME)

_INDEX_ATTRIBUTE = "index"
# Setters that add a row when they assign to an index entry that does not exist yet (enlargement).
_ENLARGING_INDEXERS = ("loc", "at")
# Operators whose result is a boolean mask, which selects rows without adding any.
_MASK_OPERATORS = ("&", "|", "^", "~")
# Methods of a Series (or of its `str` accessor) that return a boolean mask.
_MASK_METHODS = (
    "isin",
    "isna",
    "isnull",
    "notna",
    "notnull",
    "between",
    "duplicated",
    "eq",
    "ne",
    "lt",
    "le",
    "gt",
    "ge",
    "contains",
    "startswith",
    "endswith",
    "match",
    "fullmatch",
)


@dataclass(frozen=True)
class IndexOrigin:
    """
    Identifies the frame that a call (or subscript) creates: its node, and the position of the output for calls that
    return several frames (e.g., `train_test_split`). Nodes are compared by identity, which is stable for as long as the
    analyzed module exists, as the property resolver also identifies nodes by identity.
    """

    node: nodes.NodeNG
    output_idx: int | None

    def __str__(self) -> str:
        description = f"{node_to_string(self.node)}[{self.output_idx}]"
        return description


@dataclass(frozen=True)
class IndexLineage:
    """The base class of the values of the `index_lineage` property."""


@dataclass(frozen=True)
class TrackedIndex(IndexLineage):
    """
    An index whose entries Dille tracks: it knows which entries the index has relative to other tracked indexes (see
    `contains`), even if it does not know their values. Only indexes whose entries are provably unique and never missing
    are tracked; an index that may have duplicate or missing entries is `Unknown`. Guarantees therefore rely on a tracked
    index for three reasons: to relate it to other indexes, to match every entry with at most one row (e.g., the right
    side of a left join), and to know that no entry is missing (e.g., in the column that `reset_index` inserts).
    """


@dataclass(frozen=True)
class Range(TrackedIndex):
    """The entries `0, ..., length-1` of a default index (a `RangeIndex`)."""

    length: int


@dataclass(frozen=True)
class SameAs(TrackedIndex):
    """The index of the frame created at `origin`, whose entries are not known."""

    origin: IndexOrigin


@dataclass(frozen=True)
class SubsetOf(TrackedIndex):
    """An unknown subset of the entries of the `parent` index: the index of the frame created at `origin`."""

    parent: TrackedIndex
    origin: IndexOrigin


@dataclass(frozen=True)
class Unknown(IndexLineage):
    """An index that is not tracked: it is not known to relate to other indexes, and may have duplicate or missing entries."""


@dataclass(frozen=True)
class NoIndex(IndexLineage):
    """No index at all: the rows are identified by their position only, as in NumPy arrays and sparse matrices."""


@dataclass(frozen=True)
class SizedIndex:
    """The index of an input of an operation that aligns rows by index, with its number of rows if it is known."""

    lineage: IndexLineage
    row_count: int | None


@dataclass(frozen=True)
class AlignedRows:
    """
    How the rows of an input relate to the rows of a result that aligns rows by index (e.g., a join):

    - `keeps_every_row`: every row of the input appears exactly once in the result.
    - `keeps_only_rows`: every row of the result is a row of the input.
    - `adds_rows`: whether the result has rows that the input lacks, which are missing in the input's columns (`None` if
      this is unknown).
    """

    keeps_every_row: bool
    keeps_only_rows: bool
    adds_rows: bool | None


@dataclass(frozen=True)
class Alignment:
    """The index of a result that aligns rows by index, and how the rows of each input relate to it."""

    lineage: IndexLineage
    row_count: int | None
    inputs: tuple[AlignedRows, ...]


_UNRELATED_ROWS = AlignedRows(keeps_every_row=False, keeps_only_rows=False, adds_rows=None)
_IDENTICAL_ROWS = AlignedRows(keeps_every_row=True, keeps_only_rows=True, adds_rows=False)


def get_origin(context: GuaranteeCalculationContext) -> IndexOrigin:
    """Identifies the frame that the current call creates."""
    origin = IndexOrigin(node=context.node, output_idx=context.output_idx)
    return origin


def is_index_attribute(node: nodes.NodeNG) -> bool:
    """Tests whether a node is the index of a frame (`X.index`)."""
    is_attribute = isinstance(node, nodes.Attribute) and node.attrname == _INDEX_ATTRIBUTE
    return is_attribute


def subset_of(parent: IndexLineage, *, origin: IndexOrigin) -> IndexLineage:
    """
    Describes the index of a frame whose rows are a subset of the rows of a frame with the `parent` index, such as a
    filtered frame. A subset of an array has no index either, and a subset of an untracked index is not tracked.
    """
    if isinstance(parent, NoIndex):
        lineage = NoIndex()
        return lineage
    if not isinstance(parent, TrackedIndex):
        lineage = Unknown()
        return lineage
    lineage = SubsetOf(parent=parent, origin=origin)
    return lineage


def contains(outer: IndexLineage, inner: IndexLineage) -> bool:
    """Tests whether every entry of the `inner` index is provably an entry of the `outer` index."""
    if not isinstance(outer, TrackedIndex) or not isinstance(inner, TrackedIndex):
        # Indexes that are not tracked cannot be related.
        return False
    if outer == inner:
        # Equal values describe the same index.
        return True
    if isinstance(outer, Range) and isinstance(inner, Range):
        is_prefix = inner.length <= outer.length
        return is_prefix
    if isinstance(inner, SubsetOf):
        is_contained = contains(outer, inner.parent)
        return is_contained
    # The indexes of different origins are not known to relate.
    return False


def resolve_index_lineage(context: GuaranteeCalculationContext, *, node: nodes.NodeNG) -> IndexLineage:
    """
    Resolves the `index_lineage` of an input of the current call. This never raises: when the lineage cannot be
    resolved (e.g., because an operation has no guarantee for it), or when the index of the input was mutated in place
    before the call (e.g., `df.index = ...`), the index is `Unknown`.
    """
    try:
        is_mutated = _is_index_mutated_in_place(context, node=node, include_name_changes=False)
        if is_mutated:
            lineage = Unknown()
            return lineage
        value = context.state.property_resolver.get_property(node=node, property=INDEX_LINEAGE)
        lineage = check_type(value, IndexLineage)
    except Exception as ex:
        logger.debug(f"The index lineage of {node_to_string(node)} is unknown: {ex!r}")
        lineage = Unknown()
    return lineage


def resolve_index_name(context: GuaranteeCalculationContext, *, node: nodes.NodeNG) -> Hashable | None:
    """
    Resolves the `index_name` of an input of the current call. Unlike `resolve_index_lineage`, it raises when the name
    cannot be resolved, as there is no value for an unknown name.
    """
    is_mutated = _is_index_mutated_in_place(context, node=node, include_name_changes=True)
    if is_mutated:
        raise GuaranteeNotImplementedError("The index (or its name) is mutated in place, which is not traced")
    name = context.state.property_resolver.get_property(node=node, property=INDEX_NAME)
    return name


def inherit_index_property(context: GuaranteeCalculationContext, *, data: nodes.NodeNG) -> Any:
    """Calculates the `index_lineage` or `index_name` of a result that keeps the index of `data`."""
    if context.property_name == INDEX_NAME:
        name = resolve_index_name(context, node=data)
        return name
    lineage = resolve_index_lineage(context, node=data)
    return lineage


def subset_index_property(context: GuaranteeCalculationContext, *, data: nodes.NodeNG) -> Any:
    """Calculates the `index_lineage` or `index_name` of a result that keeps a subset of the rows of `data`."""
    if context.property_name == INDEX_NAME:
        # Selecting rows keeps the name of the index.
        name = resolve_index_name(context, node=data)
        return name
    parent = resolve_index_lineage(context, node=data)
    origin = get_origin(context)
    lineage = subset_of(parent, origin=origin)
    return lineage


def fresh_index_property(context: GuaranteeCalculationContext) -> Any:
    """
    Calculates the `index_lineage` or `index_name` of a result with a new default index: `Range(row_count)`, which is
    `Unknown` if the `row_count` of the result is not derivable, and no name.
    """
    if context.property_name == INDEX_NAME:
        # A default `RangeIndex` has no name.
        return None
    lineage = get_fresh_range(context)
    return lineage


def get_fresh_range(context: GuaranteeCalculationContext) -> IndexLineage:
    """Describes a new default index of the result of the current call, which has one entry per row."""
    row_count = get_output_row_count(context)
    if row_count is None:
        lineage = Unknown()
        return lineage
    lineage = Range(length=row_count)
    return lineage


def get_output_row_count(context: GuaranteeCalculationContext) -> int | None:
    """
    Calculates the number of rows of the result of the current call through its own guarantees, falling back on its
    `shape` (e.g., for a Series). Returns `None` if neither is derivable.
    """
    for property_name in ("row_count", "shape"):
        try:
            prop = calculate_output_property(context, property_name=property_name)
        except Exception as ex:
            logger.debug(f"The {property_name} of {node_to_string(context.node)} is unknown: {ex!r}")
            continue
        row_count = prop if property_name == "row_count" else prop[0]
        if isinstance(row_count, int) and not isinstance(row_count, bool):
            return row_count
    # The number of rows is not derivable.
    return None


def calculate_output_property(context: GuaranteeCalculationContext, *, property_name: str, target_column: Any = None) -> Any:
    """
    Calculates another property of the result of the current call through the guarantees of that call. This is needed
    when a guarantee depends on the result itself, which the property resolver can only reach through an assigned name.
    """
    prop = calculate_node_property(
        context,
        node=context.node,
        output_idx=context.output_idx,
        property_name=property_name,
        target_column=target_column,
    )
    return prop


def calculate_node_property(
    context: GuaranteeCalculationContext,
    *,
    node: nodes.Call | nodes.Subscript,
    output_idx: int | None,
    property_name: str,
    target_column: Any = None,
) -> Any:
    """Calculates a property of the result of a call (e.g., the origin of a tracked index) through its guarantees."""
    request = GuaranteeRequest(
        state=context.state,
        node=node,
        property_name=property_name,
        output_idx=output_idx,
        target_column=target_column,
    )
    prop = context.state.guarantee_calculator.calculate(request)
    return prop


def is_unique_column(get_property: Callable[[str, Any], Any], *, column: Any) -> bool:
    """
    Tests whether the values of a column are provably unique and never missing, so that they can serve as a tracked
    index (e.g., as the key of `set_index`). `get_property(name, column)` resolves a property of the frame that holds
    the column. This never raises: a column whose properties cannot be resolved is not known to be unique.

    Besides `nunique == row_count`, the value counts must sum to `row_count`. Under the sampling design decision, the
    statistics of a sample describe the sampled population, so `nunique` alone can coincide with the size of a sample of
    a column with duplicates. The value counts rule this out, except for a sample of the population's size drawn with
    replacement after a new index was set (e.g., `resample(df).reset_index(drop=True)`), whose statistics are those of
    the population.
    """
    try:
        row_count = get_property("row_count", None)
        hasna = get_property("hasna", column)
        nunique = get_property("nunique", column)
        value_counts = dict(get_property("value_counts", column))
    except Exception as ex:
        logger.debug(f"The uniqueness of column {column!r} is unknown: {ex!r}")
        # A column whose properties are unknown is not known to be unique.
        return False
    is_unique = hasna is False and nunique == row_count and sum(value_counts.values()) == row_count
    return is_unique


def resolve_sized_index(context: GuaranteeCalculationContext, *, node: nodes.NodeNG) -> SizedIndex:
    """Resolves the index of an input of an operation that aligns rows by index, and its number of rows if known."""
    lineage = resolve_index_lineage(context, node=node)
    row_count = resolve_row_count(context, node=node)
    if isinstance(lineage, Range) and row_count is not None and row_count != lineage.length:
        # The properties contradict each other, so neither is trusted.
        sized_index = SizedIndex(lineage=Unknown(), row_count=None)
        return sized_index
    if isinstance(lineage, Range):
        row_count = lineage.length
    sized_index = SizedIndex(lineage=lineage, row_count=row_count)
    return sized_index


def resolve_row_count(context: GuaranteeCalculationContext, *, node: nodes.NodeNG) -> int | None:
    """Resolves the `row_count` of an input of the current call, or `None` if it is not derivable."""
    try:
        row_count = context.state.property_resolver.get_property(node=node, property="row_count")
    except Exception as ex:
        logger.debug(f"The row count of {node_to_string(node)} is unknown: {ex!r}")
        # The number of rows is not derivable.
        return None
    if not isinstance(row_count, int) or isinstance(row_count, bool):
        # Anything but a number of rows is not trusted.
        return None
    return row_count


def align_indexes(indexes: Sequence[SizedIndex], *, how: str, origin: IndexOrigin) -> Alignment:
    """
    Calculates the index of a result that aligns the rows of its inputs by index, as joins do: `left` and `right` keep
    the index of the first and last input, `inner` keeps the entries that all inputs share, and `outer` keeps the entries
    of any input. The rows are only related when the indexes are tracked, as a duplicate entry repeats the matching rows
    of the other inputs.
    """
    match how:
        case "left":
            alignment = _align_on_anchor(indexes, anchor_idx=0)
        case "right":
            alignment = _align_on_anchor(indexes, anchor_idx=len(indexes) - 1)
        case "inner":
            alignment = _align_on_intersection(indexes, origin=origin)
        case "outer":
            alignment = _align_on_union(indexes)
        case _:
            raise ValueError(f"Rows cannot be aligned with how={how!r}")
    return alignment


def calculate_aligned_column_property(
    context: GuaranteeCalculationContext, *, data: nodes.NodeNG, column: Any, rows: AlignedRows
) -> Any:
    """
    Calculates a statistic of a column of the aligned result, which holds the values of `column` of the input `data`
    whose rows relate to those of the result as `rows` describes. If the rows are the same, every statistic is kept.
    Otherwise, `value_counts` and `nunique` are kept if every row is kept (added rows are missing values, which are not
    counted), and `hasna` follows from the missing values of the input and the rows that are added.
    """
    property_name = context.property_name
    if rows.keeps_every_row and rows.keeps_only_rows:
        prop = context.state.property_resolver.get_property(node=data, property=property_name, column_name=column)
        return prop
    if property_name in ("value_counts", "nunique"):
        if not rows.keeps_every_row:
            raise GuaranteeNotDerivableError(
                context, reason="Which rows of this column remain depends on indexes that are not known to be related"
            )
        prop = context.state.property_resolver.get_property(node=data, property=property_name, column_name=column)
        return prop
    if property_name != "hasna":
        raise GuaranteeNotImplementedError(f"{property_name!r} is only calculated when the rows of an input are unchanged")
    input_hasna = context.state.property_resolver.get_property(node=data, property="hasna", column_name=column)
    hasna = _calculate_aligned_hasna(context, input_hasna=input_hasna, rows=rows)
    return hasna


def _calculate_aligned_hasna(context: GuaranteeCalculationContext, *, input_hasna: bool, rows: AlignedRows) -> bool:
    if rows.adds_rows is True:
        # The rows that the input lacks are missing values.
        return True
    if rows.keeps_every_row and input_hasna:
        # Every missing value of the input remains.
        return True
    if not input_hasna and (rows.keeps_only_rows or rows.adds_rows is False):
        # Removing (or repeating) rows cannot introduce missing values.
        return False
    raise GuaranteeNotDerivableError(
        context, reason="Whether missing values remain or are added depends on indexes that are not known to be related"
    )


def _align_on_anchor(indexes: Sequence[SizedIndex], *, anchor_idx: int) -> Alignment:
    """A left (or right) join keeps the index of the anchor, provided that the indexes of the other inputs are unique."""
    anchor = indexes[anchor_idx]
    # The entries of a tracked index are unique, so every row of the anchor matches at most one row of the others.
    others_are_unique = all(isinstance(item.lineage, TrackedIndex) for idx, item in enumerate(indexes) if idx != anchor_idx)
    if not others_are_unique:
        alignment = _unknown_alignment(len(indexes))
        return alignment
    inputs = list()
    for idx, item in enumerate(indexes):
        rows = _IDENTICAL_ROWS if idx == anchor_idx else _relate(item, result=anchor)
        inputs.append(rows)
    alignment = Alignment(lineage=anchor.lineage, row_count=anchor.row_count, inputs=tuple(inputs))
    return alignment


def _align_on_intersection(indexes: Sequence[SizedIndex], *, origin: IndexOrigin) -> Alignment:
    """An inner join keeps the shared entries, which are those of an input that every other input contains."""
    if not all(isinstance(item.lineage, TrackedIndex) for item in indexes):
        alignment = _unknown_alignment(len(indexes))
        return alignment
    smallest = [item for item in indexes if all(contains(other.lineage, item.lineage) for other in indexes)]
    if len(smallest) > 0:
        result = smallest[0]
    else:
        # The shared entries are a subset of the entries of any input.
        result = SizedIndex(lineage=subset_of(indexes[0].lineage, origin=origin), row_count=None)
    inputs = list()
    for item in indexes:
        is_smallest = all(contains(other.lineage, item.lineage) for other in indexes)
        rows = _refine_by_size(
            keeps_every_row=is_smallest, keeps_only_rows=True, input_rows=item.row_count, result_rows=result.row_count
        )
        inputs.append(rows)
    alignment = Alignment(lineage=result.lineage, row_count=result.row_count, inputs=tuple(inputs))
    return alignment


def _align_on_union(indexes: Sequence[SizedIndex]) -> Alignment:
    """An outer join keeps every entry, which are those of an input that contains every other input."""
    if not all(isinstance(item.lineage, TrackedIndex) for item in indexes):
        alignment = _unknown_alignment(len(indexes))
        return alignment
    largest = [item for item in indexes if all(contains(item.lineage, other.lineage) for other in indexes)]
    result = largest[0] if len(largest) > 0 else SizedIndex(lineage=Unknown(), row_count=None)
    inputs = list()
    for item in indexes:
        is_largest = all(contains(item.lineage, other.lineage) for other in indexes)
        rows = _refine_by_size(
            keeps_every_row=True, keeps_only_rows=is_largest, input_rows=item.row_count, result_rows=result.row_count
        )
        inputs.append(rows)
    alignment = Alignment(lineage=result.lineage, row_count=result.row_count, inputs=tuple(inputs))
    return alignment


def _relate(item: SizedIndex, *, result: SizedIndex) -> AlignedRows:
    keeps_every_row = contains(result.lineage, item.lineage)
    keeps_only_rows = contains(item.lineage, result.lineage)
    rows = _refine_by_size(
        keeps_every_row=keeps_every_row,
        keeps_only_rows=keeps_only_rows,
        input_rows=item.row_count,
        result_rows=result.row_count,
    )
    return rows


def _refine_by_size(
    *, keeps_every_row: bool, keeps_only_rows: bool, input_rows: int | None, result_rows: int | None
) -> AlignedRows:
    """
    Completes the relation between the rows of an input and of the result with their sizes: a tracked index that
    contains another one of the same size is equal to it (their entries are unique), and a result that contains an input
    has rows that the input lacks if it is larger.
    """
    sizes_are_known = input_rows is not None and result_rows is not None
    if sizes_are_known and input_rows == result_rows and (keeps_every_row or keeps_only_rows):
        keeps_every_row = True
        keeps_only_rows = True
    adds_rows = None
    if keeps_only_rows:
        adds_rows = False
    elif keeps_every_row and sizes_are_known:
        adds_rows = result_rows > input_rows
    rows = AlignedRows(keeps_every_row=keeps_every_row, keeps_only_rows=keeps_only_rows, adds_rows=adds_rows)
    return rows


def _unknown_alignment(input_count: int) -> Alignment:
    alignment = Alignment(lineage=Unknown(), row_count=None, inputs=tuple(_UNRELATED_ROWS for _ in range(input_count)))
    return alignment


def _is_index_mutated_in_place(context: GuaranteeCalculationContext, *, node: nodes.NodeNG, include_name_changes: bool) -> bool:
    """
    Tests whether the index of the frame that `node` refers to may be mutated in place between its last assignment and
    the current call. Such mutations are not traced, so the frame's properties would describe the index before them:

    - Assigning a new index (`df.index = ...`, also as which `df.index.rename(..., inplace=True)` is preprocessed).
    - Enlarging the frame by assigning to a new index entry (`df.loc[entry] = ...` or `df.at[...] = ...`).
    - For the name: assigning to an attribute of any index (`df.index.name = ...`), as frames can share index objects.

    The analysis rewrites other in-place operations (e.g., `df.set_index(..., inplace=True)`) into assignments.
    """
    frame_assignment = _get_frame_assignment(context, node=node)
    if frame_assignment is None:
        # The node is not a traced name (e.g., a call), which cannot have been mutated before.
        return False
    module = context.node.root()
    start = _get_statement_position(frame_assignment)
    end = _get_statement_position(context.node)
    frame_statement = frame_assignment.statement()
    for statement in module.nodes_of_class((nodes.Assign, nodes.AugAssign, nodes.AnnAssign)):
        if statement is frame_statement:
            continue
        position = _get_statement_position(statement)
        if not start <= position < end:
            continue
        targets = statement.targets if isinstance(statement, nodes.Assign) else [statement.target]
        for target in _flatten_targets(targets):
            if include_name_changes and _changes_any_index(target):
                # Index objects are shared between frames, so changing an attribute of one changes the others.
                return True
            changes_index = _changes_index(context, target=target)
            if changes_index and _refers_to(context, target=target, frame_assignment=frame_assignment):
                # The index of the frame is replaced or extended.
                return True
    # No statement mutates the index in place.
    return False


def _get_frame_assignment(context: GuaranteeCalculationContext, *, node: nodes.NodeNG) -> nodes.AssignName | None:
    root = _get_root(node)
    if isinstance(root, nodes.AssignName):
        return root
    if not isinstance(root, nodes.Name):
        # Only names refer to frames that can be mutated.
        return None
    assignment = context.state.data_tracer.resolve_to_canonical_name_node(root)
    return assignment


def _get_root(node: nodes.NodeNG) -> nodes.NodeNG:
    """Returns the object of an attribute or subscript chain, such as `df` in `df.loc[mask]`."""
    root = node
    while isinstance(root, nodes.Subscript | nodes.Attribute | nodes.AssignAttr):
        root = root.value if isinstance(root, nodes.Subscript) else root.expr
    return root


def _get_statement_position(node: nodes.NodeNG) -> tuple[int, int]:
    """Orders statements by their module-level statement, and by line within a compound statement."""
    statement = node.statement()
    line = statement.lineno if statement.lineno is not None else 0
    position = (get_root_timestamp(node), line)
    return position


def _flatten_targets(targets: Sequence[nodes.NodeNG]) -> list[nodes.NodeNG]:
    flat_targets = list()
    for target in targets:
        if isinstance(target, nodes.Tuple | nodes.List):
            flat_targets.extend(_flatten_targets(target.elts))
        else:
            flat_targets.append(target)
    return flat_targets


def _changes_any_index(target: nodes.NodeNG) -> bool:
    """Tests whether an assignment target is (an attribute of) the index of any object, such as `df.index.name`."""
    current = target
    while isinstance(current, nodes.Subscript | nodes.Attribute | nodes.AssignAttr):
        is_index = isinstance(current, nodes.Attribute | nodes.AssignAttr) and current.attrname == _INDEX_ATTRIBUTE
        if is_index:
            # The target is (an attribute of) an index.
            return True
        current = current.value if isinstance(current, nodes.Subscript) else current.expr
    # The target does not involve an index.
    return False


def _changes_index(context: GuaranteeCalculationContext, *, target: nodes.NodeNG) -> bool:
    """Tests whether an assignment target replaces the index of a frame, or can add a row to it."""
    replaces_index = isinstance(target, nodes.AssignAttr) and target.attrname == _INDEX_ATTRIBUTE
    if replaces_index:
        # `df.index = ...` replaces the index.
        return True
    if not isinstance(target, nodes.Subscript):
        # Other attributes (e.g., `df.columns`) do not change the index.
        return False
    indexer = target.value
    is_enlarging_indexer = isinstance(indexer, nodes.Attribute) and indexer.attrname in _ENLARGING_INDEXERS
    if not is_enlarging_indexer:
        # Assigning to a column (e.g., `df["a"] = ...`) does not add rows.
        return False
    row_key = target.slice.elts[0] if isinstance(target.slice, nodes.Tuple) else target.slice
    selects_existing_rows = is_mask_or_slice(context, node=row_key)
    can_add_row = not selects_existing_rows
    return can_add_row


def _refers_to(context: GuaranteeCalculationContext, *, target: nodes.NodeNG, frame_assignment: nodes.AssignName) -> bool:
    """Tests whether the object of an assignment target is the frame, also through another name (e.g., `b = a`)."""
    root = _get_root(target)
    if not isinstance(root, nodes.Name):
        # Only names can refer to the frame.
        return False
    try:
        assignment = context.state.data_tracer.resolve_to_canonical_name_node(root)
    except Exception:
        # Without a traced assignment, the name may still refer to the frame.
        refers_to_frame = root.name == frame_assignment.name
        return refers_to_frame
    refers_to_frame = assignment is frame_assignment
    return refers_to_frame


def is_mask_or_slice(context: GuaranteeCalculationContext, *, node: nodes.NodeNG) -> bool:
    """
    Tests whether a row key is syntactically a slice or a boolean mask (a comparison, a logical combination thereof, or a
    call of a method that returns a mask, such as `isin`), which selects existing rows. Names are resolved to their
    assigned values; other keys are not recognized.
    """
    value = node
    if isinstance(value, nodes.Name):
        try:
            value = context.state.data_tracer.resolve_to_assigned_value_node(value)
        except Exception:
            # An unresolved name is not recognized.
            return False
    if isinstance(value, nodes.Slice | nodes.Compare | nodes.BoolOp):
        # A slice or a comparison selects existing rows.
        return True
    if isinstance(value, nodes.BinOp | nodes.UnaryOp):
        is_mask_operation = value.op in _MASK_OPERATORS
        return is_mask_operation
    is_mask_method = (
        isinstance(value, nodes.Call) and isinstance(value.func, nodes.Attribute) and value.func.attrname in _MASK_METHODS
    )
    return is_mask_method
