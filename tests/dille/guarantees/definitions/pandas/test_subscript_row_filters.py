"""
Specifications of the row structure of subscripts: selecting columns keeps every row, whereas a boolean mask or a slice
keeps a number of rows that depends on the data. Compared with the values that pandas calculates.
"""

from textwrap import dedent

import pytest

from tests.dille.guarantees.guarantee_test_util import FitArgumentTestCase, assert_not_derivable, load

_MIXED = "mixed_dataset_with_missing_values"
_LABELS = "binary_labels"
# The reason of SUB-0006, which a subscript that selects rows by a mask or a slice gives.
_ROW_FILTER_REASON = "A boolean mask or a slice keeps the rows that it selects, whose number depends on the data"


class TestSubscriptRows(FitArgumentTestCase):
    def _walk(self, selection: str) -> None:
        body = f'X = data[["x1", "x2", "x3"]]\n{dedent(selection).strip()}\ny = labels["y"]\n'
        self.walk_body(body, data=_MIXED, labels=_LABELS)

    @pytest.mark.parametrize(
        "selection,columns",
        [
            ('X = X[["x1", "x3"]]', ["x1", "x3"]),
            (
                """
                C = ["x2"]
                X = X[C]
                """,
                ["x2"],
            ),
        ],
    )
    def test_keeps_every_row_when_selecting_columns(self, selection: str, columns: list[str]):
        expected = load(_MIXED)[columns]
        self._walk(selection)
        assert self.fit_property("X", "row_count") == len(expected)
        assert self.fit_property("X", "shape") == expected.shape

    @pytest.mark.parametrize(
        "selection",
        [
            'X = X[X["x3"] > 0]',
            """
            M = X["x3"] > 0
            X = X[M]
            """,
            """
            C = X["x3"]
            M = C.isin([1.0, 2.0])
            X = X[M]
            """,
            'X = X[(X["x3"] > 0) & (X["x2"] < 0)]',
            "X = X[10:20]",
        ],
    )
    def test_does_not_derive_the_rows_of_masks_and_slices(self, selection: str):
        data = load(_MIXED)
        assert len(data[data["x3"] > 0]) < len(data)
        self._walk(selection)
        for property_name in ["row_count", "shape"]:
            cause = assert_not_derivable(lambda: self.fit_property("X", property_name), guarantee_prefix="SUB-0006")
            # The subscript itself is not derivable because it selects rows, rather than an operation that precedes it.
            assert cause.property_name == property_name
            assert cause.reason == _ROW_FILTER_REASON
