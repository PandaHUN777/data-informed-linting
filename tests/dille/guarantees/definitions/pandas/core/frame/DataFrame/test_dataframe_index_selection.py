"""
Specifications of the guarantees of DataFrame methods that select rows by index entry: `reindex` and `filter` along
the rows, and `drop` of rows. They are derivable as far as the index is known (see `index_lineage`). Compared with the values
that pandas calculates.
"""

import pandas

from dille.guarantees.calculators.index_lineage import Range, SubsetOf, Unknown
from dille.guarantees.guarantee_not_implemented_error import GuaranteeNotImplementedError
from tests.dille.guarantees.guarantee_test_util import FitArgumentTestCase, assert_caused_by, assert_not_derivable, load

_MIXED = "mixed_dataset_with_missing_values"
_LABELS = "binary_labels"
_COLUMNS = ["x1", "x2", "x3", "color"]


class _IndexSelectionTestCase(FitArgumentTestCase):
    def _walk(self, statements: str) -> None:
        self.walk_body(f'X = data[{_COLUMNS!r}]\n{statements}\ny = labels["y"]', data=_MIXED, labels=_LABELS)

    def _data(self) -> pandas.DataFrame:
        data = load(_MIXED)[_COLUMNS]
        return data


class TestReindexRows(_IndexSelectionTestCase):
    def test_reindexes_a_default_index_to_literal_entries(self):
        data = self._data()
        for entries in [[0, 1, 2], [0, 1, 20000], list(range(len(data))), list(range(len(data) + 5))]:
            expected = data.reindex(entries)
            self._walk(f"X = X.reindex({entries!r})")
            assert self.fit_property("X", "columns") == _COLUMNS
            assert self.fit_property("X", "row_count") == len(expected), entries[:3]
            assert self.fit_property("X", "hasna", "x3") == expected["x3"].hasnans, entries[:3]
            if set(data.index) <= set(entries):
                # Every row is kept; added rows are missing values.
                assert self.fit_property("X", "value_counts", "color") == expected["color"].value_counts().to_dict()
            else:
                assert_not_derivable(lambda: self.fit_property("X", "value_counts", "color"), guarantee_prefix="DF-0056")
        self._walk("X = X.reindex([0, 1, 2])")
        assert self.fit_property("X", "index_lineage") == Range(length=3)

    def test_reindexes_to_the_index_of_a_subset(self):
        data = self._data()
        subset = data.dropna(subset=["x1"])
        expected = data.reindex(index=subset.index)
        self._walk('S = X.dropna(subset=["x1"])\nX = X.reindex(index=S.index)')
        assert self.fit_property("X", "row_count") == len(expected)
        assert self.fit_property("X", "hasna", "x3") is expected["x3"].hasnans is False
        assert_not_derivable(lambda: self.fit_property("X", "nunique", "x3"), guarantee_prefix="DF-0056")
        lineage = self.fit_property("X", "index_lineage")
        assert isinstance(lineage, SubsetOf) and "dropna" in lineage.origin.node.as_string()

    def test_reindexes_a_subset_to_the_index_of_its_frame(self):
        data = self._data()
        expected = data.dropna(subset=["x1"]).reindex(data.index)
        self._walk('S = X.dropna(subset=["x1"])\nX = S.reindex(X.index)')
        assert self.fit_property("X", "row_count") == len(expected)
        # Every row of the subset is kept, and the rows that it lacks are added as missing values.
        assert self.fit_property("X", "value_counts", "x1") == expected["x1"].value_counts().to_dict()
        assert self.fit_property("X", "hasna", "x1") is expected["x1"].hasnans is True
        assert self.fit_property("X", "index_lineage") == Range(length=len(data))

    def test_rejects_unresolved_indexes_and_fill_values(self):
        self._walk("L = X.x1\nX = X.reindex(L)")
        assert_caused_by(lambda: self.fit_property("X", "row_count"), GuaranteeNotImplementedError)
        self._walk("X = X.reindex([0, 20000], fill_value=0)")
        assert_caused_by(lambda: self.fit_property("X", "hasna", "x3"), GuaranteeNotImplementedError)


class TestDropRows(_IndexSelectionTestCase):
    def test_counts_the_rows_that_literal_index_entries_remove(self):
        data = self._data()
        cases = [
            ("X = X.drop(index=[0, 1])", data.drop(index=[0, 1])),
            ("X = X.drop([0, 1, 1])", data.drop([0, 1, 1])),
            ("X = X.drop(5)", data.drop(5)),
            ('X = X.drop(index=[0], columns=["x2"])', data.drop(index=[0], columns=["x2"])),
            ('X = X.drop(index=[0, 20000], errors="ignore")', data.drop(index=[0, 20000], errors="ignore")),
        ]
        for statements, expected in cases:
            self._walk(statements)
            assert self.fit_property("X", "row_count") == len(expected), statements
            assert self.fit_property("X", "shape") == expected.shape, statements
            assert_not_derivable(lambda: self.fit_property("X", "nunique", "x3"), guarantee_prefix="DF-0015")
            assert self.fit_property("X", "hasna", "x3") is False

    def test_counts_the_rows_that_the_index_of_a_subset_removes(self):
        data = self._data()
        sample = data.sample(n=100, random_state=0)
        expected = data.drop(sample.index)
        self._walk("S = X.sample(n=100)\nX = X.drop(S.index)")
        assert self.fit_property("X", "row_count") == len(expected)
        lineage = self.fit_property("X", "index_lineage")
        assert isinstance(lineage, SubsetOf) and lineage.parent == Range(length=len(data))

    def test_rejects_rows_that_a_mask_removes(self):
        # `df.drop(df[mask].index)`: how many rows the mask selects depends on the data.
        self._walk('S = X[X["x3"] > 0]\nX = X.drop(S.index)')
        assert_not_derivable(lambda: self.fit_property("X", "row_count"), guarantee_prefix="SUB-0006")
        # An entry of an index with duplicate entries removes every row with that entry.
        self._walk('X = X.set_index("color")\nX = X.drop(index=["red"])')
        assert self.fit_property("X", "index_lineage") == Unknown()
        assert_not_derivable(lambda: self.fit_property("X", "row_count"), guarantee_prefix="DF-0079")


class TestFilterRows(_IndexSelectionTestCase):
    def test_counts_the_rows_whose_default_index_entries_match(self):
        data = self._data()
        cases = [
            ("X = X.filter(items=[0, 5, 20000], axis=0)", data.filter(items=[0, 5, 20000], axis=0)),
            ('X = X.filter(like="99", axis=0)', data.filter(like="99", axis=0)),
            ('X = X.filter(regex="^1.$", axis=0)', data.filter(regex="^1.$", axis=0)),
        ]
        for statements, expected in cases:
            self._walk(statements)
            assert self.fit_property("X", "row_count") == len(expected), statements
            assert self.fit_property("X", "shape") == expected.shape, statements
            assert self.fit_property("X", "hasna", "x3") is expected["x3"].hasnans is False
            assert_not_derivable(lambda: self.fit_property("X", "hasna", "x1"), guarantee_prefix="DF-0055")
            assert_not_derivable(lambda: self.fit_property("X", "nunique", "x3"), guarantee_prefix="DF-0055")

    def test_keeps_every_property_if_every_index_entry_matches(self):
        data = self._data()
        expected = data.filter(regex="[0-9]", axis=0)
        self._walk('X = X.filter(regex="[0-9]", axis=0)')
        assert self.fit_property("X", "nunique", "x1") == expected["x1"].nunique()
        assert self.fit_property("X", "hasna", "x1") is expected["x1"].hasnans is True

    def test_rejects_rows_of_unknown_indexes(self):
        self._walk('X = X.set_index("color")\nX = X.filter(like="r", axis=0)')
        assert_not_derivable(lambda: self.fit_property("X", "row_count"), guarantee_prefix="DF-0055")
