"""Specifications of how tracked indexes relate and align, independently of the guarantees that derive them."""

import astroid

from dille.guarantees.calculators.index_lineage import (
    AlignedRows,
    IndexOrigin,
    NoIndex,
    Range,
    SameAs,
    SizedIndex,
    SubsetOf,
    TrackedIndex,
    Unknown,
    align_indexes,
    contains,
    subset_of,
)

_FIRST_ORIGIN = IndexOrigin(node=astroid.extract_node("a = f()").value, output_idx=None)
_SECOND_ORIGIN = IndexOrigin(node=astroid.extract_node("b = g()").value, output_idx=None)
_ORIGIN = IndexOrigin(node=astroid.extract_node("c = h()").value, output_idx=None)


def test_compares_origins_by_node_identity_and_output():
    node = _FIRST_ORIGIN.node
    assert IndexOrigin(node=node, output_idx=0) == IndexOrigin(node=node, output_idx=0)
    assert IndexOrigin(node=node, output_idx=0) != IndexOrigin(node=node, output_idx=1)
    # Equal source code at another node is another frame.
    assert IndexOrigin(node=astroid.extract_node("a = f()").value, output_idx=None) != _FIRST_ORIGIN


def test_distinguishes_tracked_indexes_from_unknown_indexes_and_arrays():
    assert isinstance(Range(length=3), TrackedIndex)
    assert isinstance(SameAs(origin=_FIRST_ORIGIN), TrackedIndex)
    assert isinstance(SubsetOf(parent=Range(length=3), origin=_ORIGIN), TrackedIndex)
    assert not isinstance(Unknown(), TrackedIndex)
    assert not isinstance(NoIndex(), TrackedIndex)


def test_subsets_keep_arrays_and_unknown_indexes():
    assert subset_of(Range(length=3), origin=_ORIGIN) == SubsetOf(parent=Range(length=3), origin=_ORIGIN)
    assert subset_of(Unknown(), origin=_ORIGIN) == Unknown()
    assert subset_of(NoIndex(), origin=_ORIGIN) == NoIndex()


def test_distinguishes_subsets_of_the_same_parent():
    train = SubsetOf(parent=Range(length=10), origin=IndexOrigin(node=_ORIGIN.node, output_idx=0))
    test = SubsetOf(parent=Range(length=10), origin=IndexOrigin(node=_ORIGIN.node, output_idx=1))
    assert train != test
    assert not contains(train, test)
    assert contains(Range(length=10), train)


def test_contains_prefixes_of_default_indexes_and_nested_subsets():
    assert contains(Range(length=5), Range(length=3))
    assert not contains(Range(length=3), Range(length=5))
    nested = SubsetOf(parent=SubsetOf(parent=SameAs(origin=_FIRST_ORIGIN), origin=_ORIGIN), origin=_SECOND_ORIGIN)
    assert contains(SameAs(origin=_FIRST_ORIGIN), nested)
    assert not contains(nested, SameAs(origin=_FIRST_ORIGIN))
    # Indexes of different origins, or unknown indexes, are not related.
    assert not contains(SameAs(origin=_FIRST_ORIGIN), SameAs(origin=_SECOND_ORIGIN))
    assert not contains(Range(length=5), SameAs(origin=_FIRST_ORIGIN))
    assert not contains(Unknown(), Unknown())
    assert not contains(NoIndex(), NoIndex())


def test_aligns_equal_indexes_row_for_row():
    index = SizedIndex(lineage=SameAs(origin=_FIRST_ORIGIN), row_count=None)
    same_rows = AlignedRows(keeps_every_row=True, keeps_only_rows=True, adds_rows=False)
    for how in ["left", "right", "inner", "outer"]:
        alignment = align_indexes([index, index], how=how, origin=_ORIGIN)
        assert alignment.lineage == index.lineage, how
        assert alignment.inputs == (same_rows, same_rows), how


def test_aligns_a_subset_with_its_parent():
    parent = SizedIndex(lineage=Range(length=10), row_count=10)
    subset = SizedIndex(lineage=SubsetOf(parent=Range(length=10), origin=_ORIGIN), row_count=4)
    left = align_indexes([subset, parent], how="left", origin=_ORIGIN)
    assert (left.lineage, left.row_count) == (subset.lineage, 4)
    assert left.inputs[1] == AlignedRows(keeps_every_row=False, keeps_only_rows=True, adds_rows=False)
    outer = align_indexes([subset, parent], how="outer", origin=_ORIGIN)
    assert (outer.lineage, outer.row_count) == (parent.lineage, 10)
    # The subset's columns are missing in the rows that it lacks.
    assert outer.inputs[0] == AlignedRows(keeps_every_row=True, keeps_only_rows=False, adds_rows=True)
    inner = align_indexes([subset, parent], how="inner", origin=_ORIGIN)
    assert (inner.lineage, inner.row_count) == (subset.lineage, 4)
    right = align_indexes([subset, parent], how="right", origin=_ORIGIN)
    assert (right.lineage, right.row_count) == (parent.lineage, 10)


def test_aligns_a_subset_of_full_size_as_equal_labels():
    parent = SizedIndex(lineage=Range(length=10), row_count=10)
    subset = SizedIndex(lineage=SubsetOf(parent=Range(length=10), origin=_ORIGIN), row_count=10)
    outer = align_indexes([subset, parent], how="outer", origin=_ORIGIN)
    assert outer.inputs[0] == AlignedRows(keeps_every_row=True, keeps_only_rows=True, adds_rows=False)


def test_aligns_default_indexes_of_different_lengths():
    short = SizedIndex(lineage=Range(length=3), row_count=3)
    long = SizedIndex(lineage=Range(length=5), row_count=5)
    outer = align_indexes([short, long], how="outer", origin=_ORIGIN)
    assert (outer.lineage, outer.row_count) == (Range(length=5), 5)
    assert outer.inputs[0].adds_rows is True
    inner = align_indexes([short, long], how="inner", origin=_ORIGIN)
    assert (inner.lineage, inner.row_count) == (Range(length=3), 3)
    assert inner.inputs[1] == AlignedRows(keeps_every_row=False, keeps_only_rows=True, adds_rows=False)


def test_keeps_the_anchor_of_a_left_join_with_unrelated_unique_labels():
    anchor = SizedIndex(lineage=SameAs(origin=_FIRST_ORIGIN), row_count=7)
    other = SizedIndex(lineage=SameAs(origin=_SECOND_ORIGIN), row_count=9)
    left = align_indexes([anchor, other], how="left", origin=_ORIGIN)
    assert (left.lineage, left.row_count) == (anchor.lineage, 7)
    assert left.inputs[0] == AlignedRows(keeps_every_row=True, keeps_only_rows=True, adds_rows=False)
    assert left.inputs[1] == AlignedRows(keeps_every_row=False, keeps_only_rows=False, adds_rows=None)


def test_does_not_relate_unrelated_or_unknown_labels():
    first = SizedIndex(lineage=SameAs(origin=_FIRST_ORIGIN), row_count=7)
    second = SizedIndex(lineage=SameAs(origin=_SECOND_ORIGIN), row_count=9)
    outer = align_indexes([first, second], how="outer", origin=_ORIGIN)
    assert (outer.lineage, outer.row_count) == (Unknown(), None)
    # An outer join keeps every row of tracked indexes, but whether it adds rows is unknown.
    assert outer.inputs[0] == AlignedRows(keeps_every_row=True, keeps_only_rows=False, adds_rows=None)
    inner = align_indexes([first, second], how="inner", origin=_ORIGIN)
    assert inner.lineage == SubsetOf(parent=first.lineage, origin=_ORIGIN)
    assert inner.row_count is None
    # Duplicate index entries repeat the rows of the anchor of a left join.
    unknown = SizedIndex(lineage=Unknown(), row_count=7)
    left = align_indexes([first, unknown], how="left", origin=_ORIGIN)
    assert (left.lineage, left.row_count) == (Unknown(), None)
    assert left.inputs[0] == AlignedRows(keeps_every_row=False, keeps_only_rows=False, adds_rows=None)
