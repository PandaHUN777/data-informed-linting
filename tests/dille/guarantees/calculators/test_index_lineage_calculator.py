"""Specifications of how label sets relate and align, independently of the guarantees that derive them."""

import astroid

from dille.guarantees.calculators.index_lineage import (
    AlignedRows,
    LabelOrigin,
    LabelSet,
    NoLabels,
    Range,
    SameAs,
    SubsetOf,
    Unknown,
    align_label_sets,
    contains,
    is_label_set,
    subset_of,
)

_FIRST_ORIGIN = LabelOrigin(node=astroid.extract_node("a = f()").value, output_idx=None)
_SECOND_ORIGIN = LabelOrigin(node=astroid.extract_node("b = g()").value, output_idx=None)
_ORIGIN = LabelOrigin(node=astroid.extract_node("c = h()").value, output_idx=None)


def test_compares_origins_by_node_identity_and_output():
    node = _FIRST_ORIGIN.node
    assert LabelOrigin(node=node, output_idx=0) == LabelOrigin(node=node, output_idx=0)
    assert LabelOrigin(node=node, output_idx=0) != LabelOrigin(node=node, output_idx=1)
    # Equal source code at another node is another frame.
    assert LabelOrigin(node=astroid.extract_node("a = f()").value, output_idx=None) != _FIRST_ORIGIN


def test_distinguishes_label_sets_from_unknown_labels_and_arrays():
    assert is_label_set(Range(length=3))
    assert is_label_set(SameAs(origin=_FIRST_ORIGIN))
    assert is_label_set(SubsetOf(parent=Range(length=3), origin=_ORIGIN))
    assert not is_label_set(Unknown())
    assert not is_label_set(NoLabels())


def test_subsets_keep_arrays_and_unknown_labels():
    assert subset_of(Range(length=3), origin=_ORIGIN) == SubsetOf(parent=Range(length=3), origin=_ORIGIN)
    assert subset_of(Unknown(), origin=_ORIGIN) == Unknown()
    assert subset_of(NoLabels(), origin=_ORIGIN) == NoLabels()


def test_distinguishes_subsets_of_the_same_parent():
    train = SubsetOf(parent=Range(length=10), origin=LabelOrigin(node=_ORIGIN.node, output_idx=0))
    test = SubsetOf(parent=Range(length=10), origin=LabelOrigin(node=_ORIGIN.node, output_idx=1))
    assert train != test
    assert not contains(train, test)
    assert contains(Range(length=10), train)


def test_contains_prefixes_of_default_indexes_and_nested_subsets():
    assert contains(Range(length=5), Range(length=3))
    assert not contains(Range(length=3), Range(length=5))
    nested = SubsetOf(parent=SubsetOf(parent=SameAs(origin=_FIRST_ORIGIN), origin=_ORIGIN), origin=_SECOND_ORIGIN)
    assert contains(SameAs(origin=_FIRST_ORIGIN), nested)
    assert not contains(nested, SameAs(origin=_FIRST_ORIGIN))
    # Labels of different origins, or unknown labels, are not related.
    assert not contains(SameAs(origin=_FIRST_ORIGIN), SameAs(origin=_SECOND_ORIGIN))
    assert not contains(Range(length=5), SameAs(origin=_FIRST_ORIGIN))
    assert not contains(Unknown(), Unknown())
    assert not contains(NoLabels(), NoLabels())


def test_aligns_equal_labels_row_for_row():
    labels = LabelSet(lineage=SameAs(origin=_FIRST_ORIGIN), row_count=None)
    same_rows = AlignedRows(keeps_every_row=True, keeps_only_rows=True, adds_rows=False)
    for how in ["left", "right", "inner", "outer"]:
        alignment = align_label_sets([labels, labels], how=how, origin=_ORIGIN)
        assert alignment.lineage == labels.lineage, how
        assert alignment.inputs == (same_rows, same_rows), how


def test_aligns_a_subset_with_its_parent():
    parent = LabelSet(lineage=Range(length=10), row_count=10)
    subset = LabelSet(lineage=SubsetOf(parent=Range(length=10), origin=_ORIGIN), row_count=4)
    left = align_label_sets([subset, parent], how="left", origin=_ORIGIN)
    assert (left.lineage, left.row_count) == (subset.lineage, 4)
    assert left.inputs[1] == AlignedRows(keeps_every_row=False, keeps_only_rows=True, adds_rows=False)
    outer = align_label_sets([subset, parent], how="outer", origin=_ORIGIN)
    assert (outer.lineage, outer.row_count) == (parent.lineage, 10)
    # The subset's columns are missing in the rows that it lacks.
    assert outer.inputs[0] == AlignedRows(keeps_every_row=True, keeps_only_rows=False, adds_rows=True)
    inner = align_label_sets([subset, parent], how="inner", origin=_ORIGIN)
    assert (inner.lineage, inner.row_count) == (subset.lineage, 4)
    right = align_label_sets([subset, parent], how="right", origin=_ORIGIN)
    assert (right.lineage, right.row_count) == (parent.lineage, 10)


def test_aligns_a_subset_of_full_size_as_equal_labels():
    parent = LabelSet(lineage=Range(length=10), row_count=10)
    subset = LabelSet(lineage=SubsetOf(parent=Range(length=10), origin=_ORIGIN), row_count=10)
    outer = align_label_sets([subset, parent], how="outer", origin=_ORIGIN)
    assert outer.inputs[0] == AlignedRows(keeps_every_row=True, keeps_only_rows=True, adds_rows=False)


def test_aligns_default_indexes_of_different_lengths():
    short = LabelSet(lineage=Range(length=3), row_count=3)
    long = LabelSet(lineage=Range(length=5), row_count=5)
    outer = align_label_sets([short, long], how="outer", origin=_ORIGIN)
    assert (outer.lineage, outer.row_count) == (Range(length=5), 5)
    assert outer.inputs[0].adds_rows is True
    inner = align_label_sets([short, long], how="inner", origin=_ORIGIN)
    assert (inner.lineage, inner.row_count) == (Range(length=3), 3)
    assert inner.inputs[1] == AlignedRows(keeps_every_row=False, keeps_only_rows=True, adds_rows=False)


def test_keeps_the_anchor_of_a_left_join_with_unrelated_unique_labels():
    anchor = LabelSet(lineage=SameAs(origin=_FIRST_ORIGIN), row_count=7)
    other = LabelSet(lineage=SameAs(origin=_SECOND_ORIGIN), row_count=9)
    left = align_label_sets([anchor, other], how="left", origin=_ORIGIN)
    assert (left.lineage, left.row_count) == (anchor.lineage, 7)
    assert left.inputs[0] == AlignedRows(keeps_every_row=True, keeps_only_rows=True, adds_rows=False)
    assert left.inputs[1] == AlignedRows(keeps_every_row=False, keeps_only_rows=False, adds_rows=None)


def test_does_not_relate_unrelated_or_unknown_labels():
    first = LabelSet(lineage=SameAs(origin=_FIRST_ORIGIN), row_count=7)
    second = LabelSet(lineage=SameAs(origin=_SECOND_ORIGIN), row_count=9)
    outer = align_label_sets([first, second], how="outer", origin=_ORIGIN)
    assert (outer.lineage, outer.row_count) == (Unknown(), None)
    # An outer join keeps every row of unique labels, but whether it adds rows is unknown.
    assert outer.inputs[0] == AlignedRows(keeps_every_row=True, keeps_only_rows=False, adds_rows=None)
    inner = align_label_sets([first, second], how="inner", origin=_ORIGIN)
    assert inner.lineage == SubsetOf(parent=first.lineage, origin=_ORIGIN)
    assert inner.row_count is None
    # Duplicate labels repeat the rows of the anchor of a left join.
    unknown = LabelSet(lineage=Unknown(), row_count=7)
    left = align_label_sets([first, unknown], how="left", origin=_ORIGIN)
    assert (left.lineage, left.row_count) == (Unknown(), None)
    assert left.inputs[0] == AlignedRows(keeps_every_row=False, keeps_only_rows=False, adds_rows=None)
