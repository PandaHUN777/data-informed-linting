"""
Specifications of the `index_name` of operations that join indexes (`get_joined_index_name`): `DataFrame.join`
(DF-0090), `DataFrame.align` (DF-0077), and column-wise `pandas.concat` (PD-0026), compared with the names that pandas
gives.
"""

import pandas
import pytest

from tests.dille.guarantees.guarantee_test_util import FitArgumentTestCase, assert_not_derivable, load
from tests.dille.guarantees.index_lineage_test_util import RECORDS

_PREFIX = 'R = records.set_index("id")\nA = R[["key"]]\nB = R[["weight"]]\nU = B.rename_axis(None)\n'
_HOWS = ["left", "right", "inner", "outer"]


class TestJoinedIndexNames(FitArgumentTestCase):
    def _walk(self, statements: str) -> None:
        self.walk_body(f'{_PREFIX}{statements}\ny = R["weight"]', records=RECORDS)

    @pytest.mark.parametrize("how", _HOWS)
    def test_keeps_the_name_that_joined_indexes_share(self, how: str):
        records = load(RECORDS).set_index("id")
        expected_join = records[["key"]].join(records[["weight"]], how=how)
        self._walk(f'X = A.join(B, how="{how}")')
        assert self.fit_property("X", "index_name") == expected_join.index.name == "id"
        expected_alignment, _ = records[["key"]].align(records[["weight"]], join=how, axis=0)
        self._walk(f'X, Z = A.align(B, join="{how}", axis=0)')
        assert self.fit_property("X", "index_name") == expected_alignment.index.name == "id"

    @pytest.mark.parametrize("join", ["inner", "outer"])
    def test_keeps_the_name_that_concatenated_indexes_share(self, join: str):
        records = load(RECORDS).set_index("id")
        expected = pandas.concat([records[["key"]], records[["weight"]]], axis=1, join=join)
        self._walk(f'X = pandas.concat([A, B], axis=1, join="{join}")')
        assert self.fit_property("X", "index_name") == expected.index.name == "id"

    @pytest.mark.parametrize(
        "statements,guarantee_prefix",
        [
            *((f'X = A.join(U, how="{how}")', "DF-0090") for how in _HOWS),
            *((f'X, Z = A.align(U, join="{how}", axis=0)', "DF-0077") for how in _HOWS),
            *((f'X = pandas.concat([A, U], axis=1, join="{join}")', "PD-0026") for join in ["inner", "outer"]),
        ],
    )
    def test_does_not_derive_the_name_of_joined_indexes_with_different_names(self, statements: str, guarantee_prefix: str):
        # pandas names the result after either index, depending on the order of the index entries.
        self._walk(statements)
        assert_not_derivable(lambda: self.fit_property("X", "index_name"), guarantee_prefix=guarantee_prefix)

    def test_keeps_the_name_of_the_frame_in_a_join_on_a_key_column(self):
        records = load(RECORDS).rename_axis("row")
        expected = records.join(load("unique_key_lookup").set_index("key"), on="key")
        self.walk_body(
            'R = records.rename_axis("row")\nU = lookup.set_index("key")\nX = R.join(U, on="key")\ny = X["weight"]',
            records=RECORDS,
            lookup="unique_key_lookup",
        )
        assert self.fit_property("X", "index_name") == expected.index.name == "row"
