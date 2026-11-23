"""Specifications of how tracked indexes relate and align, independently of the guarantees that derive them."""

import astroid
import pytest

from dille.guarantees.calculators.index_lineage import (
    Alignment,
    IndexLineage,
    IndexOrigin,
    NoIndex,
    Range,
    RowMapping,
    SameAs,
    SizedIndex,
    SubsetOf,
    TrackedIndex,
    Unknown,
    align_indexes,
    contains,
    map_rows_by_size,
    subset_of,
)

_FIRST_ORIGIN = IndexOrigin(node=astroid.extract_node("a = f()").value, output_idx=None)
_SECOND_ORIGIN = IndexOrigin(node=astroid.extract_node("b = g()").value, output_idx=None)
_ORIGIN = IndexOrigin(node=astroid.extract_node("c = h()").value, output_idx=None)
_OTHER_ORIGIN = IndexOrigin(node=astroid.extract_node("d = k()").value, output_idx=None)

_BIJECTION = RowMapping(is_injective=True, is_surjective=True)
_UNKNOWN_MAPPING = RowMapping(is_injective=None, is_surjective=None)
# A larger input whose rows the result only partly keeps, and a smaller input whose rows the result extends.
_DROPS_ROWS = RowMapping(is_injective=False, is_surjective=True)
_ADDS_ROWS = RowMapping(is_injective=True, is_surjective=False)

_PARENT = SizedIndex(lineage=Range(length=10), row_count=10)
_SUBSET = SizedIndex(lineage=SubsetOf(parent=Range(length=10), origin=_ORIGIN), row_count=4)
_SHORT = SizedIndex(lineage=Range(length=3), row_count=3)
_LONG = SizedIndex(lineage=Range(length=5), row_count=5)
_FIRST = SizedIndex(lineage=SameAs(origin=_FIRST_ORIGIN), row_count=7)
_SECOND = SizedIndex(lineage=SameAs(origin=_SECOND_ORIGIN), row_count=9)
# The size of an untracked index is not resolved (see `resolve_sized_index`).
_UNKNOWN = SizedIndex(lineage=Unknown(), row_count=None)


class TestIndexOrigin:
    def test_compares_origins_by_node_and_output(self):
        node = _FIRST_ORIGIN.node
        assert IndexOrigin(node=node, output_idx=0) == IndexOrigin(node=node, output_idx=0)
        assert IndexOrigin(node=node, output_idx=0) != IndexOrigin(node=node, output_idx=1)

    def test_distinguishes_equal_source_code_at_another_node(self):
        other_node = astroid.extract_node("a = f()").value
        assert other_node.as_string() == _FIRST_ORIGIN.node.as_string()
        assert IndexOrigin(node=other_node, output_idx=None) != _FIRST_ORIGIN


class TestTrackedIndexes:
    def test_tracks_default_indexes_indexes_of_an_origin_and_their_subsets(self):
        assert isinstance(Range(length=3), TrackedIndex)
        assert isinstance(SameAs(origin=_FIRST_ORIGIN), TrackedIndex)
        assert isinstance(SubsetOf(parent=Range(length=3), origin=_ORIGIN), TrackedIndex)

    def test_does_not_track_unknown_indexes_and_arrays(self):
        assert not isinstance(Unknown(), TrackedIndex)
        assert not isinstance(NoIndex(), TrackedIndex)


class TestSubsetOf:
    def test_subsets_a_tracked_index(self):
        assert subset_of(Range(length=3), origin=_ORIGIN) == SubsetOf(parent=Range(length=3), origin=_ORIGIN)

    def test_keeps_arrays_and_unknown_indexes(self):
        assert subset_of(Unknown(), origin=_ORIGIN) == Unknown()
        assert subset_of(NoIndex(), origin=_ORIGIN) == NoIndex()

    def test_distinguishes_subsets_of_the_same_parent(self):
        train = SubsetOf(parent=Range(length=10), origin=IndexOrigin(node=_ORIGIN.node, output_idx=0))
        test = SubsetOf(parent=Range(length=10), origin=IndexOrigin(node=_ORIGIN.node, output_idx=1))
        assert train != test
        assert not contains(train, test)
        assert not contains(test, train)
        assert contains(Range(length=10), train)
        assert contains(Range(length=10), test)


class TestContains:
    def test_contains_shorter_default_indexes(self):
        assert contains(Range(length=5), Range(length=3))
        assert not contains(Range(length=3), Range(length=5))

    @pytest.mark.parametrize(
        "outer_length,inner_length,expected",
        [(5, 4, True), (5, 5, True), (5, 6, False), (0, 0, True), (3, 0, True), (0, 1, False)],
    )
    def test_contains_default_indexes_up_to_their_length(self, outer_length: int, inner_length: int, expected: bool):
        assert contains(Range(length=outer_length), Range(length=inner_length)) == expected

    def test_contains_subsets_of_contained_indexes(self):
        subset = SubsetOf(parent=Range(length=10), origin=_ORIGIN)
        assert contains(Range(length=10), subset)
        assert contains(Range(length=11), subset)
        assert not contains(Range(length=9), subset)
        assert not contains(subset, Range(length=10))

    def test_contains_nested_subsets(self):
        root = SameAs(origin=_FIRST_ORIGIN)
        intermediate = SubsetOf(parent=root, origin=_ORIGIN)
        nested = SubsetOf(parent=intermediate, origin=_SECOND_ORIGIN)
        assert contains(root, nested)
        assert contains(intermediate, nested)
        assert not contains(nested, root)
        assert not contains(nested, intermediate)

    def test_does_not_contain_nested_subsets_of_another_intermediate_subset(self):
        root = SameAs(origin=_FIRST_ORIGIN)
        nested = SubsetOf(parent=SubsetOf(parent=root, origin=_ORIGIN), origin=_SECOND_ORIGIN)
        # The same root, but another intermediate subset, which may hold other entries.
        other_intermediate = SubsetOf(parent=root, origin=_OTHER_ORIGIN)
        assert not contains(other_intermediate, nested)
        assert not contains(nested, other_intermediate)
        assert contains(root, other_intermediate)

    def test_does_not_relate_indexes_of_different_origins(self):
        assert not contains(SameAs(origin=_FIRST_ORIGIN), SameAs(origin=_SECOND_ORIGIN))
        assert not contains(Range(length=5), SameAs(origin=_FIRST_ORIGIN))
        assert not contains(SameAs(origin=_FIRST_ORIGIN), Range(length=5))

    @pytest.mark.parametrize(
        "outer,inner",
        [
            (Unknown(), Unknown()),
            (NoIndex(), NoIndex()),
            (Range(length=5), Unknown()),
            (Unknown(), Range(length=5)),
            (Range(length=5), NoIndex()),
            (NoIndex(), Range(length=5)),
        ],
    )
    def test_does_not_relate_untracked_indexes(self, outer: IndexLineage, inner: IndexLineage):
        assert not contains(outer, inner)


class TestMapRowsBySize:
    @pytest.mark.parametrize(
        "is_input_contained,is_result_contained,input_rows,result_rows,expected",
        [
            # Indexes that contain each other are equal, whatever their (unknown) sizes.
            (True, True, 5, 5, _BIJECTION),
            (True, True, None, None, _BIJECTION),
            # A tracked index that contains another one of the same size is equal to it.
            (True, False, 5, 5, _BIJECTION),
            (False, True, 5, 5, _BIJECTION),
            # The larger side has rows that the other lacks.
            (True, False, 3, 5, _ADDS_ROWS),
            (False, True, 5, 3, _DROPS_ROWS),
            # Without both sizes, only the contained side is known to map completely.
            (True, False, None, 5, RowMapping(is_injective=True, is_surjective=None)),
            (True, False, 3, None, RowMapping(is_injective=True, is_surjective=None)),
            (False, True, None, 3, RowMapping(is_injective=None, is_surjective=True)),
            (False, True, 5, None, RowMapping(is_injective=None, is_surjective=True)),
            # Without containment, equal sizes do not relate the rows.
            (False, False, 5, 5, _UNKNOWN_MAPPING),
            (False, False, 3, 5, _UNKNOWN_MAPPING),
            (False, False, None, None, _UNKNOWN_MAPPING),
        ],
    )
    def test_maps_rows_by_containment_and_size(
        self,
        is_input_contained: bool,
        is_result_contained: bool,
        input_rows: int | None,
        result_rows: int | None,
        expected: RowMapping,
    ):
        mapping = map_rows_by_size(
            is_input_contained=is_input_contained,
            is_result_contained=is_result_contained,
            input_rows=input_rows,
            result_rows=result_rows,
        )
        assert mapping == expected


class TestAlignIndexes:
    @pytest.mark.parametrize("how", ["left", "right", "inner", "outer"])
    def test_aligns_equal_indexes_row_for_row(self, how: str):
        index = SizedIndex(lineage=SameAs(origin=_FIRST_ORIGIN), row_count=None)
        alignment = align_indexes([index, index], how=how, origin=_ORIGIN)
        assert alignment == Alignment(lineage=index.lineage, row_count=None, inputs=(_BIJECTION, _BIJECTION))

    @pytest.mark.parametrize(
        "indexes,how,expected",
        [
            ([_SUBSET, _PARENT], "left", Alignment(lineage=_SUBSET.lineage, row_count=4, inputs=(_BIJECTION, _DROPS_ROWS))),
            ([_PARENT, _SUBSET], "left", Alignment(lineage=_PARENT.lineage, row_count=10, inputs=(_BIJECTION, _ADDS_ROWS))),
            ([_SUBSET, _PARENT], "right", Alignment(lineage=_PARENT.lineage, row_count=10, inputs=(_ADDS_ROWS, _BIJECTION))),
            ([_PARENT, _SUBSET], "right", Alignment(lineage=_SUBSET.lineage, row_count=4, inputs=(_DROPS_ROWS, _BIJECTION))),
            ([_SUBSET, _PARENT], "inner", Alignment(lineage=_SUBSET.lineage, row_count=4, inputs=(_BIJECTION, _DROPS_ROWS))),
            ([_PARENT, _SUBSET], "inner", Alignment(lineage=_SUBSET.lineage, row_count=4, inputs=(_DROPS_ROWS, _BIJECTION))),
            ([_SUBSET, _PARENT], "outer", Alignment(lineage=_PARENT.lineage, row_count=10, inputs=(_ADDS_ROWS, _BIJECTION))),
            ([_PARENT, _SUBSET], "outer", Alignment(lineage=_PARENT.lineage, row_count=10, inputs=(_BIJECTION, _ADDS_ROWS))),
        ],
    )
    def test_aligns_a_subset_with_its_parent(self, indexes: list[SizedIndex], how: str, expected: Alignment):
        alignment = align_indexes(indexes, how=how, origin=_ORIGIN)
        assert alignment == expected

    @pytest.mark.parametrize(
        "indexes,how,expected",
        [
            ([_SHORT, _LONG], "left", Alignment(lineage=Range(length=3), row_count=3, inputs=(_BIJECTION, _DROPS_ROWS))),
            ([_LONG, _SHORT], "left", Alignment(lineage=Range(length=5), row_count=5, inputs=(_BIJECTION, _ADDS_ROWS))),
            ([_SHORT, _LONG], "right", Alignment(lineage=Range(length=5), row_count=5, inputs=(_ADDS_ROWS, _BIJECTION))),
            ([_LONG, _SHORT], "right", Alignment(lineage=Range(length=3), row_count=3, inputs=(_DROPS_ROWS, _BIJECTION))),
            ([_SHORT, _LONG], "inner", Alignment(lineage=Range(length=3), row_count=3, inputs=(_BIJECTION, _DROPS_ROWS))),
            ([_LONG, _SHORT], "inner", Alignment(lineage=Range(length=3), row_count=3, inputs=(_DROPS_ROWS, _BIJECTION))),
            ([_SHORT, _LONG], "outer", Alignment(lineage=Range(length=5), row_count=5, inputs=(_ADDS_ROWS, _BIJECTION))),
            ([_LONG, _SHORT], "outer", Alignment(lineage=Range(length=5), row_count=5, inputs=(_BIJECTION, _ADDS_ROWS))),
        ],
    )
    def test_aligns_default_indexes_of_different_lengths(self, indexes: list[SizedIndex], how: str, expected: Alignment):
        alignment = align_indexes(indexes, how=how, origin=_ORIGIN)
        assert alignment == expected

    @pytest.mark.parametrize("how", ["left", "right", "inner", "outer"])
    def test_aligns_a_subset_of_full_size_as_its_parent(self, how: str):
        full_subset = SizedIndex(lineage=SubsetOf(parent=Range(length=10), origin=_ORIGIN), row_count=10)
        alignment = align_indexes([full_subset, _PARENT], how=how, origin=_ORIGIN)
        assert alignment.row_count == 10
        assert alignment.inputs == (_BIJECTION, _BIJECTION)

    def test_aligns_the_shared_entries_of_several_indexes(self):
        middle = SizedIndex(lineage=Range(length=7), row_count=7)
        alignment = align_indexes([_PARENT, _LONG, middle], how="inner", origin=_ORIGIN)
        assert alignment == Alignment(lineage=Range(length=5), row_count=5, inputs=(_DROPS_ROWS, _BIJECTION, _DROPS_ROWS))

    @pytest.mark.parametrize(
        "indexes,how,expected",
        [
            ([_FIRST, _SECOND], "left", Alignment(lineage=_FIRST.lineage, row_count=7, inputs=(_BIJECTION, _UNKNOWN_MAPPING))),
            ([_SECOND, _FIRST], "left", Alignment(lineage=_SECOND.lineage, row_count=9, inputs=(_BIJECTION, _UNKNOWN_MAPPING))),
            (
                [_FIRST, _SECOND],
                "right",
                Alignment(lineage=_SECOND.lineage, row_count=9, inputs=(_UNKNOWN_MAPPING, _BIJECTION)),
            ),
            ([_SECOND, _FIRST], "right", Alignment(lineage=_FIRST.lineage, row_count=7, inputs=(_UNKNOWN_MAPPING, _BIJECTION))),
        ],
    )
    def test_keeps_the_anchor_of_a_join_with_unrelated_unique_indexes(
        self, indexes: list[SizedIndex], how: str, expected: Alignment
    ):
        alignment = align_indexes(indexes, how=how, origin=_ORIGIN)
        assert alignment == expected

    @pytest.mark.parametrize("indexes", [[_FIRST, _SECOND], [_SECOND, _FIRST]])
    def test_subsets_the_first_index_in_an_inner_join_of_unrelated_indexes(self, indexes: list[SizedIndex]):
        alignment = align_indexes(indexes, how="inner", origin=_ORIGIN)
        # Design decision: the shared entries are an unknown subset of every index, of which the first is recorded.
        shared_entries = RowMapping(is_injective=None, is_surjective=True)
        assert alignment == Alignment(
            lineage=SubsetOf(parent=indexes[0].lineage, origin=_ORIGIN),
            row_count=None,
            inputs=(shared_entries, shared_entries),
        )

    @pytest.mark.parametrize("indexes", [[_FIRST, _SECOND], [_SECOND, _FIRST]])
    def test_does_not_track_an_outer_join_of_unrelated_indexes(self, indexes: list[SizedIndex]):
        alignment = align_indexes(indexes, how="outer", origin=_ORIGIN)
        # Every row of a tracked index remains once, but whether rows are added is not known.
        every_row_once = RowMapping(is_injective=True, is_surjective=None)
        assert alignment == Alignment(lineage=Unknown(), row_count=None, inputs=(every_row_once, every_row_once))

    @pytest.mark.parametrize(
        "indexes,how",
        [
            ([_FIRST, _UNKNOWN], "left"),
            ([_UNKNOWN, _FIRST], "right"),
            ([_FIRST, _UNKNOWN], "inner"),
            ([_UNKNOWN, _FIRST], "inner"),
            ([_FIRST, _UNKNOWN], "outer"),
            ([_UNKNOWN, _FIRST], "outer"),
        ],
    )
    def test_does_not_relate_rows_to_an_untracked_index(self, indexes: list[SizedIndex], how: str):
        alignment = align_indexes(indexes, how=how, origin=_ORIGIN)
        # Duplicate entries of the untracked index may repeat the rows of the other index.
        assert alignment == Alignment(lineage=Unknown(), row_count=None, inputs=(_UNKNOWN_MAPPING, _UNKNOWN_MAPPING))

    @pytest.mark.parametrize(
        "indexes,how,expected",
        [
            ([_UNKNOWN, _FIRST], "left", Alignment(lineage=Unknown(), row_count=None, inputs=(_BIJECTION, _UNKNOWN_MAPPING))),
            ([_FIRST, _UNKNOWN], "right", Alignment(lineage=Unknown(), row_count=None, inputs=(_UNKNOWN_MAPPING, _BIJECTION))),
        ],
    )
    def test_keeps_the_rows_of_an_untracked_anchor_of_a_join_with_a_unique_index(
        self, indexes: list[SizedIndex], how: str, expected: Alignment
    ):
        alignment = align_indexes(indexes, how=how, origin=_ORIGIN)
        assert alignment == expected
