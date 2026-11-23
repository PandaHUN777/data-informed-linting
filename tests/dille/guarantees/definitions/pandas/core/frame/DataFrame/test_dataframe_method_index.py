"""
Specifications of how DataFrame methods propagate the index: they keep it, keep a subset of its entries, give a new
default index, or make it unknown. Every expectation is checked against the index that pandas produces.
"""

import pandas

from dille.guarantees.calculators.index_lineage import Range, SameAs, Unknown
from dille.guarantees.guarantee_not_implemented_error import GuaranteeNotImplementedError
from tests.dille.guarantees.guarantee_test_util import assert_caused_by, assert_not_derivable, load
from tests.dille.guarantees.index_lineage_test_util import MIXED, RECORDS, ROWS, IndexLineageTestCase


class TestIndexKeepingMethods(IndexLineageTestCase):
    def test_keeps_the_index_and_its_name(self):
        data = load(MIXED)[["x1", "x2", "x3", "color"]]
        cases = [
            ("X = X.copy()", data.copy()),
            ('X = X.astype("float32", errors="ignore")', data.astype("float32", errors="ignore")),
            ("X = X.fillna(0)", data.fillna(0)),
            ("X = X.bfill()", data.bfill()),
            ('X = X.select_dtypes(include="number")', data.select_dtypes(include="number")),
            ('X = X.sort_values("x2")', data.sort_values("x2")),
            ('X = X.drop(columns=["x1"])', data.drop(columns=["x1"])),
            ('X = X.filter(items=["x1", "x2"])', data.filter(items=["x1", "x2"])),
            ('X = X.rename(columns={"x1": "a"})', data.rename(columns={"x1": "a"})),
            ('X = X.reindex(columns=["x1", "new"])', data.reindex(columns=["x1", "new"])),
            ("X = X.dropna(axis=1)", data.dropna(axis=1)),
            ("X = X.sample(n=2, axis=1)", data.sample(n=2, axis=1)),
            ('X = X.pop("x2")', data.copy().pop("x2")),
        ]
        for statements, expected in cases:
            self.walk_statements(statements)
            assert set(expected.index) == set(data.index), statements
            assert self.lineage() == Range(length=ROWS), statements
            assert self.fit_property("X", "index_name") is None, statements

    def test_renames_the_index_without_changing_its_entries(self):
        self.walk_statements('X = X.rename_axis("row")')
        assert self.lineage() == Range(length=ROWS)
        assert self.fit_property("X", "index_name") == "row"

    def test_renames_the_index_through_a_mapping_of_its_name(self):
        self.walk_statements('X = X.rename_axis("row")\nX = X.rename_axis(index={"row": "line"})')
        assert self.fit_property("X", "index_name") == "line"

    def test_keeps_the_name_of_the_index_when_renaming_the_columns_axis(self):
        self.walk_statements('X = X.rename_axis("row")\nX = X.rename_axis(columns="c")')
        assert self.fit_property("X", "index_name") == "row"


class TestRowSelectingMethods(IndexLineageTestCase):
    def test_keeps_a_subset_of_the_index(self):
        data = load(MIXED)[["x1", "x2", "x3", "color"]]
        cases = [
            ("X = X.dropna()", "dropna", data.dropna()),
            ('X = X.drop_duplicates(subset=["color"])', "drop_duplicates", data.drop_duplicates(subset=["color"])),
            ('X = X.query("x2 > 0")', "query", data.query("x2 > 0")),
            ("X = X.drop(index=[0, 1])", "drop", data.drop(index=[0, 1])),
            ("X = X.filter(items=[0, 5], axis=0)", "filter", data.filter(items=[0, 5], axis=0)),
            ("X = X.sample(n=10)", "sample", data.sample(n=10)),
        ]
        for statements, origin_snippet, expected in cases:
            self.walk_statements(statements)
            assert expected.index.isin(data.index).all() and expected.index.is_unique, statements
            self.assert_subset(self.lineage(), origin_snippet=origin_snippet, parent=Range(length=ROWS))
            assert self.fit_property("X", "index_name") is None, statements


class TestReindexingMethods(IndexLineageTestCase):
    def test_gives_a_new_default_index(self):
        data = load(MIXED)[["x1", "x2", "x3", "color"]]
        cases = [
            ("X = X.reset_index(drop=True)", data.reset_index(drop=True)),
            ("X = X.reset_index()", data.reset_index()),
            ("X = X.sort_values('x2', ignore_index=True)", data.sort_values("x2", ignore_index=True)),
            ("X = X.sample(n=10, ignore_index=True)", data.sample(n=10, ignore_index=True)),
        ]
        for statements, expected in cases:
            self.walk_statements(statements)
            assert expected.index.equals(pandas.RangeIndex(len(expected))), statements
            assert self.lineage() == Range(length=len(expected)), statements
            assert self.fit_property("X", "index_name") is None, statements

    def test_makes_the_index_unknown_when_its_entries_may_repeat_or_change(self):
        data = load(MIXED)[["x1", "x2", "x3", "color"]]
        cases = [
            ("X = X.sample(n=20000, replace=True)", data.sample(n=20000, replace=True, random_state=0)),
            ("X = X.rename(index={0: 1})", data.rename(index={0: 1})),
            ('X = X.set_index("color")', data.set_index("color")),
        ]
        for statements, expected in cases:
            self.walk_statements(statements)
            assert not expected.index.is_unique, statements
            assert self.lineage() == Unknown(), statements


class TestSetIndex(IndexLineageTestCase):
    def test_sets_a_unique_key_as_a_tracked_index_of_its_own(self):
        self.walk_body('X = records.set_index("id")\ny = X["weight"]', records=RECORDS)
        lineage = self.lineage()
        assert isinstance(lineage, SameAs)
        assert "set_index" in lineage.origin.node.as_string()
        assert self.fit_property("X", "index_name") == "id"
        assert load(RECORDS).set_index("id").index.is_unique

    def test_sets_a_duplicated_or_incomplete_key_as_an_unknown_index(self):
        records = load(RECORDS)
        for key in ["key", "group", "value"]:
            self.walk_body(f'X = records.set_index("{key}")\ny = X["weight"]', records=RECORDS)
            index = records.set_index(key).index
            assert not index.is_unique or index.hasnans, key
            assert self.lineage() == Unknown(), key
            assert self.fit_property("X", "index_name") == key, key

    def test_does_not_support_a_multi_index(self):
        for statements in [
            'X = records.set_index(["id", "group"])',
            'X = records.set_index("id")\nX = X.set_index("group", append=True)',
        ]:
            self.walk_body(f'{statements}\ny = X["weight"]', records=RECORDS)
            for property_name in ["index_lineage", "index_name"]:
                assert_caused_by(lambda: self.fit_property("X", property_name), GuaranteeNotImplementedError)


class TestInPlaceMutations(IndexLineageTestCase):
    # The analysis does not trace assignments to attributes or indexers, which it skips in safe mode, as in production.
    RUN_SAFE = True

    def test_makes_the_index_unknown_after_assigning_it(self):
        for statements in [
            'Z = X\nZ.index = X["x2"]\nX = X.copy()',
            'X.index = X["x2"]\nX = X.copy()',
            "X.loc[20000] = 0\nX = X.copy()",
        ]:
            self.walk_statements(statements)
            assert self.lineage() == Unknown(), statements

    def test_keeps_the_index_after_assigning_values_to_existing_rows(self):
        data = load(MIXED)[["x1", "x2", "x3", "color"]]
        data.loc[data["x2"] > 0, "x3"] = 0
        assert data.index.equals(pandas.RangeIndex(ROWS))
        for statements in ['X.loc[X["x2"] > 0, "x3"] = 0\nX = X.copy()', 'X["x9"] = 0\nX = X.copy()']:
            self.walk_statements(statements)
            assert self.lineage() == Range(length=ROWS), statements

    def test_does_not_resolve_the_name_after_changing_any_index(self):
        # An attribute chain (`Z.index.name`) renames the index of `Z`, which may be the frame itself (#74).
        self.walk_statements('Z = X.copy()\nZ.index.name = "row"\nX = X.copy()')
        assert self.lineage() == Range(length=ROWS)
        assert_not_derivable(lambda: self.fit_property("X", "index_name"), guarantee_prefix="DF-0083")
