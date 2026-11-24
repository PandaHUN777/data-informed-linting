"""Specifications of the guarantees of `DataFrame.reset_index`, compared with the values that pandas calculates."""

import pandas

from dille.guarantees.calculators.index_lineage import Range
from dille.guarantees.guarantee_not_implemented_error import GuaranteeNotImplementedError
from tests.dille.guarantees.guarantee_test_util import (
    FitArgumentTestCase,
    assert_caused_by,
    assert_not_derivable,
    load,
    spearman_dict,
)

_NUMERIC = "numeric_uniform_dataset"
_MIXED = "mixed_dataset_with_missing_values"
_LABELS = "binary_labels"
_RECORDS = "keyed_records"


class TestResetIndexGuarantees(FitArgumentTestCase):
    def _walk(self, statements: str, *, data: str = _NUMERIC) -> None:
        self.walk_body(f'X = data[["x1", "x2"]]\n{statements}\ny = labels["y"]', data=data, labels=_LABELS)

    def _assert_inserted_column(self, expected: pandas.DataFrame, *, column: str) -> None:
        assert self.fit_property("X", "columns") == list(expected.columns)
        assert self.fit_property("X", "column_count") == expected.shape[1]
        assert self.fit_property("X", "shape") == expected.shape
        assert self.fit_property("X", "row_count") == len(expected)
        assert self.fit_property("X", "nunique", column) == expected[column].nunique()
        assert self.fit_property("X", "value_counts", column) == expected[column].value_counts().to_dict()
        assert self.fit_property("X", "hasna", column) is expected[column].hasnans is False

    def test_inserts_a_default_index_after_reading_a_file(self):
        expected = load(_NUMERIC)[["x1", "x2"]].reset_index()
        self._walk("X = X.reset_index()")
        self._assert_inserted_column(expected, column="index")
        assert self.fit_property("X", "dtype", "index") == expected["index"].dtype.name
        assert self.fit_property("X", "nunique", "x1") == expected["x1"].nunique()
        assert self.fit_property("X", "index_lineage") == Range(length=len(expected))
        # The correlations with the inserted column depend on the order of the rows.
        assert_not_derivable(lambda: self.fit_property("X", "spearman", "x1"), guarantee_prefix="DF-0102")

    def test_counts_the_unique_entries_of_a_key_but_not_their_values(self):
        records = load(_RECORDS)
        expected = records.set_index("id").reset_index()
        self.walk_body('X = records.set_index("id")\nX = X.reset_index()\ny = X["weight"]', records=_RECORDS)
        assert self.fit_property("X", "columns") == list(expected.columns)
        assert self.fit_property("X", "nunique", "id") == expected["id"].nunique()
        assert self.fit_property("X", "hasna", "id") is expected["id"].hasnans is False
        # The index lineage does not record the values of the entries of the index that `set_index` creates.
        assert_caused_by(lambda: self.fit_property("X", "value_counts", "id"), GuaranteeNotImplementedError)
        assert self.fit_property("X", "value_counts", "weight") == expected["weight"].value_counts().to_dict()

    def test_names_the_inserted_column(self):
        data = load(_NUMERIC)[["x1", "x2"]]
        cases = [
            ('X = X.reset_index(names="row")', data.reset_index(names="row"), "row"),
            ('X = X.rename_axis("row")\nX = X.reset_index()', data.rename_axis("row").reset_index(), "row"),
            (
                'X = X.rename(columns={"x1": "index"})\nX = X.reset_index()',
                data.rename(columns={"x1": "index"}).reset_index(),
                "level_0",
            ),
        ]
        for statements, expected, column in cases:
            self._walk(statements)
            assert self.fit_property("X", "columns") == list(expected.columns), statements
            assert self.fit_property("X", "nunique", column) == expected[column].nunique(), statements
        self._walk('X = X.rename(columns={"x1": "index", "x2": "level_0"})\nX = X.reset_index()')
        assert_caused_by(lambda: self.fit_property("X", "columns"), ValueError)

    def test_counts_the_unique_entries_of_a_subset_but_not_their_values(self):
        expected = load(_MIXED)[["x1", "x2"]].dropna(subset=["x1"]).reset_index()
        self._walk('X = X.dropna(subset=["x1"])\nX = X.reset_index()', data=_MIXED)
        assert self.fit_property("X", "row_count") == len(expected)
        assert self.fit_property("X", "nunique", "index") == expected["index"].nunique()
        assert self.fit_property("X", "hasna", "index") is False
        assert_not_derivable(lambda: self.fit_property("X", "value_counts", "index"), guarantee_prefix="DF-0101")

    def test_rejects_statistics_of_unknown_indexes(self):
        self._walk("X = X.sample(n=100, replace=True)\nX = X.reset_index()")
        assert self.fit_property("X", "columns") == ["index", "x1", "x2"]
        for property_name in ["nunique", "value_counts", "hasna"]:
            assert_not_derivable(lambda: self.fit_property("X", property_name, "index"), guarantee_prefix="DF-0101")

    def test_rejects_unresolved_names_of_the_index(self):
        # The names of a MultiIndex are not resolved.
        self.walk_body('X = records.set_index(["key", "group"])\nX = X.reset_index()\ny = X["weight"]', records=_RECORDS)
        assert_caused_by(lambda: self.fit_property("X", "columns"), GuaranteeNotImplementedError)

    def test_keeps_everything_when_dropping_the_index(self):
        expected = load(_NUMERIC)[["x1", "x2"]].reset_index(drop=True)
        self._walk("X = X.reset_index(drop=True)")
        assert self.fit_property("X", "columns") == ["x1", "x2"]
        assert self.fit_property("X", "shape") == expected.shape
        assert self.fit_property("X", "spearman", "x1")["x2"] == spearman_dict(expected, "x1")["x2"]
        assert self.fit_property("X", "index_lineage") == Range(length=len(expected))
