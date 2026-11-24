"""Specifications of the index of the result of `Series.map` (SER-0005), checked against the index that pandas produces."""

from dille.guarantees.calculators.index_lineage import Range
from tests.dille.guarantees.guarantee_test_util import load
from tests.dille.guarantees.index_lineage_test_util import MIXED, ROWS, IndexLineageTestCase


class TestSeriesMapIndex(IndexLineageTestCase):
    def test_keeps_the_index_and_its_name(self):
        data = load(MIXED)
        assert data["color"].map(dict(red=1)).index.equals(data.index)
        self.walk_statements('S = X["color"]\nX = S.map({"red": 1})')
        assert self.lineage() == Range(length=ROWS)
        assert self.fit_property("X", "index_name") is None
