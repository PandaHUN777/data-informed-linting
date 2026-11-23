"""Specifications of the guarantees of `DataFrame.align`, compared with the values that pandas calculates."""

import pandas

from dille.guarantees.calculators.index_lineage import Range, Unknown
from tests.dille.guarantees.guarantee_test_util import (
    FitArgumentTestCase,
    assert_correlations_equal,
    assert_not_derivable,
    load,
    spearman_dict,
)

_MIXED = "mixed_dataset_with_missing_values"
_LABELS = "binary_labels"
_JOINS = ("outer", "inner", "left", "right")


class TestAlignGuarantees(FitArgumentTestCase):
    def _walk(self, statements: str) -> None:
        self.walk_body(f'X = data[["x1", "x2", "x3"]]\n{statements}', data=_MIXED, labels=_LABELS)

    def test_aligns_the_rows_of_default_indexes_of_different_lengths(self):
        data = load(_MIXED)[["x1", "x2", "x3"]]
        long_labels = pandas.concat([load(_LABELS), load(_LABELS)], ignore_index=True)
        statements = 'L = pandas.concat([labels, labels], ignore_index=True)\nX, y = X.align(L, join="{join}", axis=0)'
        for join in _JOINS:
            left, right = data.align(long_labels, join=join, axis=0)
            self._walk(statements.format(join=join))
            for parameter, expected in [("X", left), ("y", right)]:
                assert self.fit_property(parameter, "columns") == list(expected.columns), (join, parameter)
                assert self.fit_property(parameter, "row_count") == len(expected), (join, parameter)
                assert self.fit_property(parameter, "shape") == expected.shape, (join, parameter)
                assert self.fit_property(parameter, "index_lineage") == Range(length=len(expected)), (join, parameter)
            for column in ["x1", "x3"]:
                assert self.fit_property("X", "hasna", column) == left[column].hasnans, (join, column)
                assert self.fit_property("X", "value_counts", column) == left[column].value_counts().to_dict(), join
            assert self.fit_property("y", "hasna", "y") == right["y"].hasnans, join
            # Added rows are missing values, which correlations disregard.
            assert_correlations_equal(self.fit_property("X", "spearman", "x3"), spearman_dict(left, "x3"))
            if join in ("inner", "left"):
                # The longer frame keeps an unknown subset of its rows.
                assert_not_derivable(lambda: self.fit_property("y", "value_counts", "y"), guarantee_prefix="DF-0103")

    def test_aligns_the_columns_with_all_nan_columns(self):
        data = load(_MIXED)
        other = data[["x2", "color"]]
        statements = 'O = data[["x2", "color"]]\nX, y = X.align(O, join="{join}", axis=1)'
        for join in _JOINS:
            left, right = data[["x1", "x2", "x3"]].align(other, join=join, axis=1)
            self._walk(statements.format(join=join))
            assert self.fit_property("X", "columns") == list(left.columns), join
            assert self.fit_property("y", "columns") == list(right.columns), join
            assert self.fit_property("X", "row_count") == len(left), join
            for column in left.columns:
                assert self.fit_property("X", "nunique", column) == left[column].nunique(), (join, column)
                assert self.fit_property("X", "hasna", column) == left[column].hasnans, (join, column)
            for column in right.columns:
                assert self.fit_property("y", "value_counts", column) == right[column].value_counts().to_dict(), join
            assert self.fit_property("X", "index_lineage") == Range(length=len(left)), join

    def test_aligns_both_axes_by_default(self):
        data = load(_MIXED)
        left, right = data[["x1", "x2"]].align(data[["x2", "color"]].dropna(subset=["x2"]))
        self._walk('O = data[["x2", "color"]]\nO = O.dropna(subset=["x2"])\nX = X[["x1", "x2"]]\nX, y = X.align(O)')
        assert self.fit_property("X", "columns") == list(left.columns)
        assert self.fit_property("X", "row_count") == len(left)
        assert self.fit_property("X", "nunique", "x1") == left["x1"].nunique()
        assert self.fit_property("X", "hasna", "color") is left["color"].hasnans is True
        assert self.fit_property("y", "hasna", "x1") is right["x1"].hasnans is True
        # The rows of the subset are kept, and the rows that it lacks are added as missing values.
        assert self.fit_property("y", "hasna", "x2") is right["x2"].hasnans is True
        assert self.fit_property("y", "row_count") == len(right)

    def test_rejects_rows_of_unrelated_labels(self):
        self._walk('O = data[["x2"]]\nO = O.sample(n=20000, replace=True)\nX, y = X.align(O, axis=0)')
        assert_not_derivable(lambda: self.fit_property("X", "row_count"), guarantee_prefix="DF-0076")
        assert_not_derivable(lambda: self.fit_property("X", "nunique", "x1"), guarantee_prefix="DF-0103")
        assert self.fit_property("X", "index_lineage") == Unknown()
