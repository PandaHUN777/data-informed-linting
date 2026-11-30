"""Specifications of the guarantees of `pandas.merge` and `DataFrame.merge`, compared with the values that pandas calculates."""

import pandas

from dille.guarantees.calculators.index_lineage import Range, SameAs, Unknown
from dille.guarantees.guarantee_not_implemented_error import GuaranteeNotImplementedError
from tests.dille.guarantees.guarantee_test_util import FitArgumentTestCase, assert_caused_by, assert_not_derivable, load

_RECORDS = "keyed_records"
_LOOKUP = "key_lookup"
_UNIQUE_LOOKUP = "unique_key_lookup"
_HOWS = ("inner", "left", "right", "outer")


class TestMergeGuarantees(FitArgumentTestCase):
    def _walk(self, statements: str) -> None:
        self.walk_body(f'{statements}\ny = X["key"]', records=_RECORDS, lookup=_LOOKUP, unique_lookup=_UNIQUE_LOOKUP)

    def _assert_statistic(self, expected: pandas.DataFrame, *, column: str, property_name: str, case: str) -> None:
        match property_name:
            case "nunique":
                expected_value = expected[column].nunique()
            case "value_counts":
                expected_value = expected[column].value_counts().to_dict()
            case _:
                expected_value = expected[column].hasnans
        assert self.fit_property("X", property_name, column) == expected_value, (case, column, property_name)

    def test_merges_on_a_key_with_duplicate_and_missing_keys(self):
        records, lookup = load(_RECORDS), load(_LOOKUP)
        for how in _HOWS:
            expected = pandas.merge(records, lookup, on="key", how=how)
            for statements in [
                f'X = pandas.merge(records, lookup, on="key", how="{how}")',
                f'X = records.merge(lookup, how="{how}")',
            ]:
                self._walk(statements)
                assert self.fit_property("X", "columns") == list(expected.columns), statements
                assert self.fit_property("X", "column_count") == expected.shape[1], statements
                assert self.fit_property("X", "row_count") == len(expected), statements
                assert self.fit_property("X", "shape") == expected.shape, statements
                assert self.fit_property("X", "index_lineage") == Range(length=len(expected)), statements
                # The shared key holds the key of every row of the result.
                for property_name in ["nunique", "value_counts", "hasna"]:
                    self._assert_statistic(expected, column="key", property_name=property_name, case=statements)
                # Columns without missing values only get missing values from unmatched rows of the other side.
                self._assert_statistic(expected, column="weight", property_name="hasna", case=statements)
                self._assert_statistic(expected, column="score", property_name="hasna", case=statements)
            # Rows with the key `a` match twice, so the statistics of other columns are not derivable.
            assert_not_derivable(lambda: self.fit_property("X", "nunique", "weight"), guarantee_prefix="PD-0032")
            assert_not_derivable(lambda: self.fit_property("X", "spearman", "weight"), guarantee_prefix="PD-0033")

    def test_keeps_the_statistics_of_a_side_whose_rows_appear_once(self):
        records, lookup = load(_RECORDS), load(_UNIQUE_LOOKUP)
        for how in ["left", "outer"]:
            expected = pandas.merge(records, lookup, on="key", how=how)
            self._walk(f'X = pandas.merge(records, unique_lookup, on="key", how="{how}")')
            assert self.fit_property("X", "row_count") == len(expected), how
            for column in ["value", "weight", "group"]:
                for property_name in ["nunique", "value_counts", "hasna"]:
                    self._assert_statistic(expected, column=column, property_name=property_name, case=how)
            # The keys `d` and missing keys have no match.
            self._assert_statistic(expected, column="score", property_name="hasna", case=how)
        expected = pandas.merge(lookup, records, on="key", how="inner")
        self._walk('X = pandas.merge(unique_lookup, records, on="key", how="inner")')
        # Every key of the lookup but `e` matches several records.
        assert_not_derivable(lambda: self.fit_property("X", "nunique", "score"), guarantee_prefix="PD-0032")
        assert self.fit_property("X", "hasna", "score") is expected["score"].hasnans is False

    def test_merges_keys_with_different_labels(self):
        records = load(_RECORDS)
        lookup = load(_UNIQUE_LOOKUP).rename(columns={"key": "code"})
        for how in _HOWS:
            expected = pandas.merge(records, lookup, left_on="key", right_on="code", how=how)
            self._walk(
                f'L = unique_lookup.rename(columns={{"key": "code"}})\n'
                f'X = pandas.merge(records, L, left_on="key", right_on="code", how="{how}")'
            )
            assert self.fit_property("X", "columns") == list(expected.columns), how
            assert self.fit_property("X", "row_count") == len(expected), how
            for column in ["key", "code"]:
                for property_name in ["nunique", "value_counts", "hasna"]:
                    self._assert_statistic(expected, column=column, property_name=property_name, case=how)

    def test_adds_suffixes_and_the_indicator(self):
        records = load(_RECORDS)
        lookup = load(_UNIQUE_LOOKUP).rename(columns={"score": "weight"})
        expected = pandas.merge(records, lookup, on="key", suffixes=("_record", "_lookup"), indicator=True)
        self._walk(
            'L = unique_lookup.rename(columns={"score": "weight"})\n'
            'X = pandas.merge(records, L, on="key", suffixes=("_record", "_lookup"), indicator=True)'
        )
        assert self.fit_property("X", "columns") == list(expected.columns)
        assert_caused_by(lambda: self.fit_property("X", "nunique", "_merge"), GuaranteeNotImplementedError)

    def test_merges_every_pair_of_rows_in_a_cross_join(self):
        lookup = load(_UNIQUE_LOOKUP)
        expected = pandas.merge(lookup, lookup, how="cross")
        self.walk_body('X = pandas.merge(lookup, lookup, how="cross")\ny = X["key_x"]', lookup=_UNIQUE_LOOKUP)
        assert self.fit_property("X", "columns") == list(expected.columns)
        assert self.fit_property("X", "row_count") == len(expected)
        assert self.fit_property("X", "value_counts", "score_y") == expected["score_y"].value_counts().to_dict()
        assert self.fit_property("X", "index_lineage") == Range(length=len(expected))

    def test_merges_on_the_indexes_like_a_join(self):
        records = load(_RECORDS).set_index("id")
        expected = pandas.merge(records[["key"]], records[["value"]], left_index=True, right_index=True, how="outer")
        self._walk(
            'R = records.set_index("id")\nA = R[["key"]]\nB = R[["value"]]\n'
            'X = pandas.merge(A, B, left_index=True, right_index=True, how="outer")'
        )
        assert self.fit_property("X", "row_count") == len(expected)
        assert self.fit_property("X", "value_counts", "value") == expected["value"].value_counts().to_dict()
        assert self.fit_property("X", "hasna", "key") == expected["key"].hasnans
        lineage = self.fit_property("X", "index_lineage")
        assert isinstance(lineage, SameAs) and "set_index" in lineage.origin.node.as_string()
        assert self.fit_property("X", "index_name") == expected.index.name == "id"

    def test_rejects_rows_that_depend_on_joint_or_sampled_key_counts(self):
        self._walk('X = pandas.merge(records, records, on=["key", "group"])')
        assert_not_derivable(lambda: self.fit_property("X", "row_count"), guarantee_prefix="PD-0031")
        # The statistics of a sample describe its population, so its key counts do not add up to its rows.
        self._walk('S = records.sample(n=10)\nX = pandas.merge(S, lookup, on="key")')
        assert_not_derivable(lambda: self.fit_property("X", "row_count"), guarantee_prefix="PD-0031")
        # The new default index has one entry per row, so it is not derivable either.
        assert_not_derivable(lambda: self.fit_property("X", "index_lineage"), guarantee_prefix="PD-0031")

    def test_rejects_merging_a_key_column_with_row_labels(self):
        records, lookup = load(_RECORDS), load(_UNIQUE_LOOKUP).set_index("key")
        expected = pandas.merge(records, lookup, left_on="key", right_index=True)
        self._walk('U = unique_lookup.set_index("key")\nX = pandas.merge(records, U, left_on="key", right_index=True)')
        assert self.fit_property("X", "columns") == list(expected.columns)
        assert_caused_by(lambda: self.fit_property("X", "row_count"), GuaranteeNotImplementedError)
        assert self.fit_property("X", "index_lineage") == Unknown()
