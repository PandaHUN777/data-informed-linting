"""Specifications of the index of NumPy arrays (NA-0013, NA-0014, NA-0015): their rows have positions, but no index."""

import numpy
import pytest

from dille.guarantees.calculators.index_lineage import NoIndex
from tests.dille.guarantees.guarantee_test_util import load
from tests.dille.guarantees.index_lineage_test_util import MIXED, IndexLineageTestCase


class TestNumpyIndex(IndexLineageTestCase):
    @pytest.mark.parametrize(
        "statements",
        [
            "X = numpy.array(X)",
            "X = numpy.hstack([X, X])",
            "X = numpy.vstack([X, X])",
            "X = numpy.column_stack([X, X])",
            'M = X["x2"] > 0\nX = numpy.where(M, 1, 0)',
        ],
    )
    def test_describes_arrays_as_rows_without_an_index(self, statements: str):
        self.walk_statements(f'X = X[["x2", "x3"]]\n{statements}')
        assert self.lineage() == NoIndex()
        assert isinstance(numpy.array(load(MIXED)), numpy.ndarray)
