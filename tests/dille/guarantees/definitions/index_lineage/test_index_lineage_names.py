"""Specifications of the `index_name` of operations that combine frames, compared with the names that pandas gives."""

import pandas

from tests.dille.guarantees.guarantee_test_util import FitArgumentTestCase, assert_not_derivable, load

_RECORDS = "keyed_records"


class TestCombinedIndexNames(FitArgumentTestCase):
    def test_names_joined_indexes_only_if_their_names_are_the_same(self):
        records = load(_RECORDS).set_index("id")
        unnamed = records[["weight"]].rename_axis(None)
        cases = [
            ('X = A.join(B, how="{how}")', lambda how: records[["key"]].join(records[["weight"]], how=how)),
            ('X = A.join(U, how="{how}")', lambda how: records[["key"]].join(unnamed, how=how)),
            ('X, Z = A.align(U, join="{how}", axis=0)', lambda how: records[["key"]].align(unnamed, join=how, axis=0)[0]),
            ('X = pandas.concat([A, U], axis=1, join="{join}")', None),
        ]
        prefix = 'R = records.set_index("id")\nA = R[["key"]]\nB = R[["weight"]]\nU = B.rename_axis(None)\n'
        for statements, calculate in cases:
            for how in ["left", "right", "inner", "outer"]:
                if calculate is None and how in ("left", "right"):
                    continue
                if calculate is None:
                    expected = pandas.concat([records[["key"]], unnamed], axis=1, join=how)
                else:
                    expected = calculate(how)
                body = prefix + statements.format(how=how, join=how) + '\ny = R["weight"]'
                self.walk_body(body, records=_RECORDS)
                if "U" not in statements:
                    assert self.fit_property("X", "index_name") == expected.index.name == "id", (statements, how)
                    continue
                # pandas names the result after either index, depending on the order of the index entries.
                assert_not_derivable(lambda: self.fit_property("X", "index_name"), guarantee_prefix="IL-00")

    def test_keeps_the_name_of_the_frame_in_a_join_on_a_key_column(self):
        records = load(_RECORDS).rename_axis("row")
        expected = records.join(load("unique_key_lookup").set_index("key"), on="key")
        self.walk_body(
            'R = records.rename_axis("row")\nU = lookup.set_index("key")\nX = R.join(U, on="key")\ny = X["weight"]',
            records=_RECORDS,
            lookup="unique_key_lookup",
        )
        assert self.fit_property("X", "index_name") == expected.index.name == "row"
