"""Specifications of the index of the frames that the DataFrame (DF-0081) and Series (SER-0004) constructors build."""

import pandas
import sklearn.preprocessing

from dille.guarantees.calculators.index_lineage import Range, SameAs, SubsetOf, Unknown
from tests.dille.guarantees.guarantee_test_util import FitArgumentTestCase, load
from tests.dille.guarantees.index_lineage_test_util import LABELS, MIXED


class TestConstructorIndex(FitArgumentTestCase):
    def _walk(self, body: str) -> None:
        self.walk_body(body, data=MIXED, labels=LABELS)

    def test_gives_arrays_and_literals_a_default_index(self):
        row_count = len(load(MIXED))
        cases = [
            ("A = numpy.array(X)\nX = pandas.DataFrame(A)", Range(length=row_count)),
            ('A = numpy.array(X)\nX = pandas.DataFrame(A, columns=["a", "b"])', Range(length=row_count)),
            ('X = pandas.DataFrame({"a": [1, 2, 3], "b": [4, 5, 6]})', Range(length=3)),
            ("X = pandas.DataFrame([[1, 2], [3, 4]])", Range(length=2)),
            ("X = pandas.Series([1, 2, 3, 4])", Range(length=4)),
            ("X = pandas.DataFrame(X, index=[0, 1, 2])", Range(length=3)),
        ]
        for statements, expected in cases:
            self._walk(f'X = data[["x1", "x2"]]\n{statements}\ny = labels["y"]')
            assert self.fit_property("X", "index_lineage") == expected, statements
            assert self.fit_property("X", "index_name") is None, statements

    def test_keeps_the_index_of_data_and_of_an_index_argument(self):
        cases = [
            "X = pandas.DataFrame(X)",
            "X = pandas.DataFrame(X, columns=['x1'])",
            "A = numpy.array(X)\nX = pandas.DataFrame(A, index=X.index)",
            "S = X['x1']\nX = pandas.Series(S)",
        ]
        for statements in cases:
            self._walk(f'X = data[["x1", "x2"]]\nX = X.dropna()\n{statements}\ny = labels["y"]')
            lineage = self.fit_property("X", "index_lineage")
            assert isinstance(lineage, SubsetOf), statements
            assert "dropna" in lineage.origin.node.as_string(), statements

    def test_identifies_a_unique_literal_index_by_its_constructor(self):
        self._walk('X = pandas.DataFrame({"a": [1, 2]}, index=["p", "q"])\ny = labels["y"]')
        lineage = self.fit_property("X", "index_lineage")
        assert isinstance(lineage, SameAs)
        assert "DataFrame" in lineage.origin.node.as_string()

    def test_does_not_track_a_literal_index_with_duplicate_entries(self):
        self._walk('X = pandas.DataFrame({"a": [1, 2]}, index=["p", "p"])\ny = labels["y"]')
        assert self.fit_property("X", "index_lineage") == Unknown()

    def test_gives_frames_of_transformed_arrays_a_new_default_index(self):
        self._walk(
            'X = data[["x2", "x3"]]\nX = X.dropna()\nscaler = sklearn.preprocessing.StandardScaler()\n'
            'A = scaler.fit_transform(X)\nX = pandas.DataFrame(A)\ny = labels["y"]'
        )
        expected = pandas.DataFrame(sklearn.preprocessing.StandardScaler().fit_transform(load(MIXED)[["x2", "x3"]].dropna()))
        assert self.fit_property("X", "index_lineage") == Range(length=len(expected))
