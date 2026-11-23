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
behaviour. Helpers that guarantees share to calculate the index properties and the statistics of aligned results are
in `dille.guarantees.calculators.index_lineage_helpers`.
"""

import logging
from collections.abc import Hashable, Sequence
from dataclasses import dataclass
from typing import Literal, TypeAlias

import astroid.nodes as nodes

from dille.astroid_tools.node_timestamp import get_root_timestamp
from dille.astroid_tools.node_to_string import node_to_string
from dille.guarantees.calculator import GuaranteeCalculationContext
from dille.guarantees.non_derivable_guarantee import GuaranteeNotDerivableError
from dille.util.check_type import check_type

logger = logging.getLogger(__name__)

INDEX_LINEAGE = "index_lineage"
INDEX_NAME = "index_name"
# The frame-level properties that describe the index. Guarantees that apply to every property (`"*"`) must exclude them,
# as inheriting the index from an arbitrary input is rarely correct.
INDEX_PROPERTIES = (INDEX_LINEAGE, INDEX_NAME)
# How an operation aligns the rows of its inputs by index, as `how` of joins and `join` of `DataFrame.align` name it.
JoinHow: TypeAlias = Literal["left", "right", "inner", "outer"]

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
    """
    The index of an input of an operation that aligns rows by index, with its number of rows. The number of rows is only
    needed (and resolved) for a tracked index; it is `None` for other indexes and for results whose size is unknown.
    """

    lineage: IndexLineage
    row_count: int | None


@dataclass(frozen=True)
class RowMapping:
    """
    How the rows of an input of an operation that aligns rows by index (e.g., a join) map to the rows of its result,
    which pairs every row of the input with the rows of the result that have the same index entry:

    - `is_injective`: whether every row of the input maps to exactly one row of the result, so that no row of the input
      is dropped or repeated.
    - `is_surjective`: whether every row of the result comes from a row of the input, so that no row is added. Added
      rows are missing values in the columns of the input.

    Each is `None` if it is not known. A mapping that is both is a bijection: the result holds exactly the rows of the
    input (in any order).
    """

    is_injective: bool | None
    is_surjective: bool | None


@dataclass(frozen=True)
class Alignment:
    """The index of a result that aligns rows by index, its number of rows if known, and how each input maps to it."""

    lineage: IndexLineage
    row_count: int | None
    inputs: tuple[RowMapping, ...]


_BIJECTION = RowMapping(is_injective=True, is_surjective=True)
_UNKNOWN_MAPPING = RowMapping(is_injective=None, is_surjective=None)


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
    before the call (e.g., `df.index = ...`), the index is `Unknown`. This is the only failure that guarantees of the
    index silence; every other failure propagates.
    """
    try:
        is_mutated = _is_index_mutated_in_place(context, node=node, include_name_changes=False)
        if is_mutated:
            lineage = Unknown()
            return lineage
        lineage = context.state.property_resolver.get_property(node=node, property=INDEX_LINEAGE, prop_type=IndexLineage)
    except Exception as ex:
        logger.error(f"Assuming that the index of {node_to_string(node)} is Unknown, as resolving it raised: {ex!r}")
        lineage = Unknown()
    return lineage


def resolve_index_name(context: GuaranteeCalculationContext, *, node: nodes.NodeNG) -> Hashable | None:
    """
    Resolves the `index_name` of an input of the current call. Unlike `resolve_index_lineage`, it raises when the name
    cannot be resolved, as there is no value for an unknown name.
    """
    is_mutated = _is_index_mutated_in_place(context, node=node, include_name_changes=True)
    if is_mutated:
        # Tracking such mutations requires the preprocessing to rewrite them (#74), rather than a guarantee.
        raise GuaranteeNotDerivableError(context, reason="The index (or its name) is mutated in place, which is not traced")
    name = context.state.property_resolver.get_property(node=node, property=INDEX_NAME)
    return name


def resolve_sized_index(context: GuaranteeCalculationContext, *, node: nodes.NodeNG) -> SizedIndex:
    """
    Resolves the index of an input of an operation that aligns rows by index. The number of rows of a tracked index is
    resolved as well, as it can complete how the input maps to the result (see `align_indexes`); resolving it raises if
    it is not derivable.
    """
    lineage = resolve_index_lineage(context, node=node)
    if isinstance(lineage, Range):
        sized_index = SizedIndex(lineage=lineage, row_count=lineage.length)
        return sized_index
    if not isinstance(lineage, TrackedIndex):
        # The size of an untracked index does not relate it to other indexes.
        sized_index = SizedIndex(lineage=lineage, row_count=None)
        return sized_index
    row_count = context.state.property_resolver.get_property(node=node, property="row_count", prop_type=int)
    sized_index = SizedIndex(lineage=lineage, row_count=row_count)
    return sized_index


def align_indexes(indexes: Sequence[SizedIndex], *, how: JoinHow, origin: IndexOrigin) -> Alignment:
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


def is_mask_or_slice(context: GuaranteeCalculationContext, *, node: nodes.NodeNG) -> bool:
    """
    Tests whether a row key is syntactically a slice or a boolean mask, which selects existing rows: a comparison (e.g.,
    `df["a"] > 0`), a logical combination of masks (e.g., `(df["a"] > 0) & (df["b"] < 0)`), or a call of a method that
    returns a mask (e.g., `df["a"].isin([1, 2])`). Names are resolved to their assigned values; other keys are not
    recognized.
    """
    value = node
    if isinstance(value, nodes.Name):
        value = context.state.data_tracer.resolve_to_assigned_value_node(value)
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
        if idx == anchor_idx:
            # The result keeps the rows of the anchor, even if its index is not tracked.
            inputs.append(_BIJECTION)
            continue
        mapping = map_rows_by_size(
            is_input_contained=contains(anchor.lineage, item.lineage),
            is_result_contained=contains(item.lineage, anchor.lineage),
            input_rows=item.row_count,
            result_rows=anchor.row_count,
        )
        inputs.append(mapping)
    alignment = Alignment(lineage=anchor.lineage, row_count=anchor.row_count, inputs=tuple(inputs))
    return alignment


def _align_on_intersection(indexes: Sequence[SizedIndex], *, origin: IndexOrigin) -> Alignment:
    """An inner join keeps the shared entries, which are those of an input that every other input contains."""
    if not all(isinstance(item.lineage, TrackedIndex) for item in indexes):
        alignment = _unknown_alignment(len(indexes))
        return alignment
    smallest = [item for item in indexes if all(contains(other.lineage, item.lineage) for other in indexes)]
    if len(smallest) > 0:
        # Inputs that contain each other have the same index, so it does not matter which of the smallest is picked.
        result = smallest[0]
    else:
        # Design decision: no input is known to be the intersection, so the shared entries are an unknown subset of the
        # entries of every input. Only one parent can be recorded, so the result is a subset of the first input's index,
        # with an unknown size; how it relates to the other inputs is not recorded.
        result = SizedIndex(lineage=subset_of(indexes[0].lineage, origin=origin), row_count=None)
    inputs = list()
    for item in indexes:
        mapping = map_rows_by_size(
            is_input_contained=contains(result.lineage, item.lineage),
            # Every input contains the shared entries, even if they are not known.
            is_result_contained=True,
            input_rows=item.row_count,
            result_rows=result.row_count,
        )
        inputs.append(mapping)
    alignment = Alignment(lineage=result.lineage, row_count=result.row_count, inputs=tuple(inputs))
    return alignment


def _align_on_union(indexes: Sequence[SizedIndex]) -> Alignment:
    """An outer join keeps every entry, which are those of an input that contains every other input."""
    if not all(isinstance(item.lineage, TrackedIndex) for item in indexes):
        alignment = _unknown_alignment(len(indexes))
        return alignment
    largest = [item for item in indexes if all(contains(item.lineage, other.lineage) for other in indexes)]
    if len(largest) > 0:
        # Inputs that contain each other have the same index, so it does not matter which of the largest is picked.
        result = largest[0]
    else:
        # The union of unrelated tracked indexes is not a tracked index.
        result = SizedIndex(lineage=Unknown(), row_count=None)
    inputs = list()
    for item in indexes:
        mapping = map_rows_by_size(
            # Every entry of an input is part of the union, even if the union itself is not known.
            is_input_contained=True,
            is_result_contained=contains(item.lineage, result.lineage),
            input_rows=item.row_count,
            result_rows=result.row_count,
        )
        inputs.append(mapping)
    alignment = Alignment(lineage=result.lineage, row_count=result.row_count, inputs=tuple(inputs))
    return alignment


def map_rows_by_size(
    *, is_input_contained: bool, is_result_contained: bool, input_rows: int | None, result_rows: int | None
) -> RowMapping:
    """
    Maps the rows of an input with a tracked index to the rows of a result with a tracked index, where the result
    contains every entry of the input (`is_input_contained`) and/or the input contains every entry of the result
    (`is_result_contained`). Their entries are unique, so a contained input maps injectively, and a contained result
    is mapped surjectively. The sizes complete the mapping: an index that contains another one of the same size is equal
    to it, and if the sizes differ, the larger side has rows that the other lacks.
    """
    sizes_are_known = input_rows is not None and result_rows is not None
    if sizes_are_known and input_rows == result_rows and (is_input_contained or is_result_contained):
        # A tracked index that contains another one of the same size is equal to it.
        return _BIJECTION
    is_injective = None
    is_surjective = None
    if is_input_contained:
        is_injective = True
    if is_result_contained:
        is_surjective = True
    if is_input_contained and sizes_are_known:
        # The result contains the input and has more rows, which the input lacks.
        is_surjective = False
    if is_result_contained and sizes_are_known:
        # The input contains the result and has more rows, which the result drops.
        is_injective = False
    mapping = RowMapping(is_injective=is_injective, is_surjective=is_surjective)
    return mapping


def _unknown_alignment(input_count: int) -> Alignment:
    alignment = Alignment(lineage=Unknown(), row_count=None, inputs=tuple(_UNKNOWN_MAPPING for _ in range(input_count)))
    return alignment


def _is_index_mutated_in_place(context: GuaranteeCalculationContext, *, node: nodes.NodeNG, include_name_changes: bool) -> bool:
    """
    Tests whether the index of the frame that `node` refers to may be mutated in place between its last assignment and
    the current call (see `_mutates_index`). Such mutations are not traced, so the frame's properties would describe the
    index before them.

    HACK: This scans the statements between the assignment and the call, which works around mutations that the
    preprocessing does not rewrite into assignments (#74). It rewrites calls with an `inplace` argument (e.g.,
    `df.set_index(..., inplace=True)`), but not assignments to attributes or indexers (e.g., `df.index = ...`).
    TODO: Remove this scan once the preprocessing (or the data tracer) handles these mutations (#74).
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
        mutates_index = any(
            _mutates_index(context, target=target, frame_assignment=frame_assignment, include_name_changes=include_name_changes)
            for target in _flatten_targets(targets)
        )
        if mutates_index:
            return True
    # No statement mutates the index in place.
    return False


def _mutates_index(
    context: GuaranteeCalculationContext,
    *,
    target: nodes.NodeNG,
    frame_assignment: nodes.AssignName,
    include_name_changes: bool,
) -> bool:
    """
    Tests whether an assignment target mutates the index of the frame (also through another name, e.g., after `b = a`):

    - `df.index = ...` replaces the index.
    - `df.loc[entry] = ...` (or `df.at[entry, column] = ...`) adds a row if the entry does not exist yet (enlargement),
      unless the row key is a mask or a slice, which only selects existing rows.
    - For the name (`include_name_changes`), assigning to an attribute of any index (e.g., `other.index.name = ...`)
      counts as well, as frames can share index objects.

    The preprocessing splits chains, so targets are no deeper than these.
    """
    changes_any_index_attribute = (
        isinstance(target, nodes.AssignAttr)
        and isinstance(target.expr, nodes.Attribute)
        and target.expr.attrname == _INDEX_ATTRIBUTE
    )
    if include_name_changes and changes_any_index_attribute:
        # Changing an attribute of a shared index object (e.g., its name) changes it for every frame that shares it.
        return True
    replaces_index = isinstance(target, nodes.AssignAttr) and target.attrname == _INDEX_ATTRIBUTE
    is_enlarging_indexer = (
        isinstance(target, nodes.Subscript)
        and isinstance(target.value, nodes.Attribute)
        and target.value.attrname in _ENLARGING_INDEXERS
    )
    if replaces_index:
        frame = target.expr
    elif is_enlarging_indexer:
        row_key = target.slice.elts[0] if isinstance(target.slice, nodes.Tuple) else target.slice
        selects_existing_rows = is_mask_or_slice(context, node=row_key)
        if selects_existing_rows:
            # A mask or a slice only assigns to existing rows.
            return False
        frame = target.value.expr
    else:
        # Other targets (e.g., a column, or `df.columns`) do not change the index.
        return False
    if not isinstance(frame, nodes.Name):
        # Only names refer to traced frames.
        return False
    assignment = context.state.data_tracer.resolve_to_canonical_name_node(frame)
    mutates_frame = assignment is frame_assignment
    return mutates_frame


def _get_frame_assignment(context: GuaranteeCalculationContext, *, node: nodes.NodeNG) -> nodes.AssignName | None:
    root = node
    while isinstance(root, nodes.Subscript | nodes.Attribute):
        # The object of an attribute or a subscript (e.g., `df` in `df.loc[mask]`) is the frame.
        root = root.value if isinstance(root, nodes.Subscript) else root.expr
    if isinstance(root, nodes.AssignName):
        return root
    if not isinstance(root, nodes.Name):
        # Only names refer to frames that can be mutated.
        return None
    assignment = context.state.data_tracer.resolve_to_canonical_name_node(root)
    assignment = check_type(assignment, nodes.AssignName)
    return assignment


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
