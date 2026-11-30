"""
Specifications of how subscripts propagate the index (SUB-0007): selecting columns keeps it, and selecting rows keeps a
subset of its entries. Every expectation is checked against the index that pandas produces.
"""

from dille.guarantees.calculators.index_lineage import Range
from tests.dille.guarantees.guarantee_test_util import load
from tests.dille.guarantees.index_lineage_test_util import MIXED, ROWS, IndexLineageTestCase


class TestSubscriptIndex(IndexLineageTestCase):
    def test_keeps_the_index_when_selecting_columns(self):
        data = load(MIXED)[["x1", "x2", "x3", "color"]]
        for statements, expected in [
            ('X = X[["x1", "x2"]]', data[["x1", "x2"]]),
            ("X = X.loc[:, ['x1']]", data.loc[:, ["x1"]]),
        ]:
            self.walk_statements(statements)
            assert expected.index.equals(data.index), statements
            assert self.lineage() == Range(length=ROWS), statements
            assert self.fit_property("X", "index_name") is None, statements

    def test_keeps_a_subset_of_the_index_when_selecting_rows(self):
        data = load(MIXED)[["x1", "x2", "x3", "color"]]
        cases = [
            ('X = X[X["x2"] > 0]', "X['x2'] > 0", data[data["x2"] > 0]),
            ("X = X[10:20]", "X[10:20]", data[10:20]),
            ('X = X.loc[X["x2"] > 0]', "X.loc", data.loc[data["x2"] > 0]),
            ("X = X.iloc[:100]", "X.iloc", data.iloc[:100]),
            ("X = X.loc[[0, 5, 7]]", "X.loc", data.loc[[0, 5, 7]]),
        ]
        for statements, origin_snippet, expected in cases:
            self.walk_statements(statements)
            assert expected.index.isin(data.index).all() and expected.index.is_unique, statements
            self.assert_subset(self.lineage(), origin_snippet=origin_snippet, parent=Range(length=ROWS))
            assert self.fit_property("X", "index_name") is None, statements
