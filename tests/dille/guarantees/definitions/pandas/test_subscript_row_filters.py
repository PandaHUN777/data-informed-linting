"""
Specifications of the row structure of subscripts: selecting columns keeps every row, whereas a boolean mask or a slice
keeps a number of rows that depends on the data. Compared with the values that pandas calculates.
"""

from tests.dille.guarantees.guarantee_test_util import FitArgumentTestCase, assert_not_derivable, load

_MIXED = "mixed_dataset_with_missing_values"
_LABELS = "binary_labels"


class TestSubscriptRows(FitArgumentTestCase):
    def _walk(self, statements: str) -> None:
        self.walk_body(f'X = data[["x1", "x2", "x3"]]\n{statements}\ny = labels["y"]', data=_MIXED, labels=_LABELS)

    def test_keeps_every_row_when_selecting_columns(self):
        data = load(_MIXED)
        for statements, expected in [('X = X[["x1", "x3"]]', data[["x1", "x3"]]), ('C = ["x2"]\nX = X[C]', data[["x2"]])]:
            self._walk(statements)
            assert self.fit_property("X", "row_count") == len(expected), statements
            assert self.fit_property("X", "shape") == expected.shape, statements

    def test_rejects_the_rows_of_masks_and_slices(self):
        data = load(_MIXED)
        for statements in [
            'X = X[X["x3"] > 0]',
            'M = X["x3"] > 0\nX = X[M]',
            'C = X["x3"]\nM = C.isin([1.0, 2.0])\nX = X[M]',
            'X = X[(X["x3"] > 0) & (X["x2"] < 0)]',
            "X = X[10:20]",
        ]:
            self._walk(statements)
            assert_not_derivable(lambda: self.fit_property("X", "row_count"), guarantee_prefix="SUB-0006")
            assert_not_derivable(lambda: self.fit_property("X", "shape"), guarantee_prefix="SUB-0006")
        assert len(data[data["x3"] > 0]) < len(data)
