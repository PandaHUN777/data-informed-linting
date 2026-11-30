"""
Specifications of how pandas functions propagate the index: `get_dummies` (PD-0034), `to_numeric` (PN-0010), `concat`
(PD-0026), and `melt` (PD-0035). Every expectation is checked against the index that pandas produces.
"""

import pandas

from dille.guarantees.calculators.index_lineage import Range, Unknown
from tests.dille.guarantees.guarantee_test_util import load
from tests.dille.guarantees.index_lineage_test_util import MIXED, ROWS, IndexLineageTestCase


class TestPandasFunctionIndex(IndexLineageTestCase):
    def test_keeps_the_index_and_its_name(self):
        data = load(MIXED)[["x1", "x2", "x3", "color"]]
        cases = [
            ("X = pandas.get_dummies(X)", pandas.get_dummies(data)),
            ('S = X["x2"]\nX = pandas.to_numeric(S)', pandas.to_numeric(data["x2"])),
            ("X = pandas.concat([X])", pandas.concat([data])),
        ]
        for statements, expected in cases:
            self.walk_statements(statements)
            assert expected.index.equals(data.index), statements
            assert self.lineage() == Range(length=ROWS), statements
            assert self.fit_property("X", "index_name") is None, statements

    def test_gives_a_new_default_index(self):
        data = load(MIXED)[["x1", "x2", "x3", "color"]]
        cases = [
            ("X = pandas.concat([X, X], ignore_index=True)", pandas.concat([data, data], ignore_index=True)),
            ('X = pandas.melt(X, value_vars=["x1", "x2"])', pandas.melt(data, value_vars=["x1", "x2"])),
        ]
        for statements, expected in cases:
            self.walk_statements(statements)
            assert expected.index.equals(pandas.RangeIndex(len(expected))), statements
            assert self.lineage() == Range(length=len(expected)), statements
            assert self.fit_property("X", "index_name") is None, statements

    def test_makes_the_index_unknown_when_its_entries_repeat(self):
        data = load(MIXED)[["x1", "x2", "x3", "color"]]
        cases = [
            ("X = pandas.concat([X, X])", pandas.concat([data, data])),
            (
                'X = pandas.melt(X, value_vars=["x1", "x2"], ignore_index=False)',
                pandas.melt(data, value_vars=["x1", "x2"], ignore_index=False),
            ),
        ]
        for statements, expected in cases:
            self.walk_statements(statements)
            assert not expected.index.is_unique, statements
            assert self.lineage() == Unknown(), statements
            assert self.fit_property("X", "index_name") is None, statements
