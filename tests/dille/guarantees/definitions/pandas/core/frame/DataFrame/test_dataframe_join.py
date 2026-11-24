"""Specifications of the guarantees of `DataFrame.join`, compared with the values that pandas calculates."""

import pandas
import sklearn.model_selection

from dille.guarantees.calculators.index_lineage import Range, SameAs, SubsetOf, Unknown
from dille.guarantees.non_derivable_guarantee import GuaranteeNotDerivableError
from tests.dille.guarantees.guarantee_test_util import FitArgumentTestCase, assert_caused_by, assert_not_derivable, load

_MIXED = "mixed_dataset_with_missing_values"
_LABELS = "binary_labels"
_RECORDS = "keyed_records"
_UNIQUE_LOOKUP = "unique_key_lookup"


class TestJoinGuarantees(FitArgumentTestCase):
    def _walk(self, statements: str) -> None:
        self.walk_body(f'X = data[["x1", "x2", "color"]]\n{statements}\ny = labels["y"]', data=_MIXED, labels=_LABELS)

    def _assert_column_statistics(self, expected: pandas.DataFrame, *, columns: list[str]) -> None:
        for column in columns:
            assert self.fit_property("X", "nunique", column) == expected[column].nunique(), column
            assert self.fit_property("X", "value_counts", column) == expected[column].value_counts().to_dict(), column
            assert self.fit_property("X", "hasna", column) == expected[column].hasnans, column

    def test_joins_encoded_columns_of_the_same_frame_row_for_row(self):
        data = load(_MIXED)[["x1", "x2", "color"]]
        expected = data.join(pandas.get_dummies(data["color"]))
        self._walk('C = X["color"]\nD = pandas.get_dummies(C)\nX = X.join(D)')
        assert self.fit_property("X", "columns") == list(expected.columns)
        assert self.fit_property("X", "column_count") == expected.shape[1]
        assert self.fit_property("X", "row_count") == len(expected)
        assert self.fit_property("X", "shape") == expected.shape
        assert self.fit_property("X", "index_lineage") == Range(length=len(expected))
        self._assert_column_statistics(expected, columns=list(expected.columns))
        assert_not_derivable(lambda: self.fit_property("X", "spearman", "x1"), guarantee_prefix="DF-0074")

    def test_joins_a_split_with_the_frame_it_was_split_from(self):
        # `X_train.join(y_df)`: every index entry of the split is an entry of the frame it comes from. A method called on a
        # name bound by unpacking is not resolved (see `CallNameResolver`), so the split is joined to the frame here.
        data = load(_MIXED)[["x1", "x2"]]
        labels = load(_LABELS)
        X_train, _ = sklearn.model_selection.train_test_split(data, random_state=0)
        statements = (
            'X = data[["x1", "x2"]]\nX_train, X_test = sklearn.model_selection.train_test_split(X)\n'
            'X = labels.join(X_train, how="{how}")\ny = X["y"]'
        )
        for how in ["left", "right", "inner", "outer"]:
            expected = labels.join(X_train, how=how)
            self.walk_body(statements.format(how=how), data=_MIXED, labels=_LABELS)
            assert self.fit_property("X", "row_count") == len(expected), how
            assert self.fit_property("X", "columns") == list(expected.columns), how
            # The split keeps the statistics of its frame (sampling design decision); the join keeps or adds rows.
            assert self.fit_property("X", "nunique", "x1") == data["x1"].nunique(), how
            if how in ("left", "outer"):
                # The rows that the split lacks have missing values.
                assert self.fit_property("X", "hasna", "x2") is expected["x2"].hasnans is True, how
                assert self.fit_property("X", "index_lineage") == Range(length=len(labels)), how
                continue
            lineage = self.fit_property("X", "index_lineage")
            assert isinstance(lineage, SubsetOf) and "train_test_split" in lineage.origin.node.as_string(), how
            # The labels `y` are restricted to the rows of the split, which cannot introduce missing values.
            assert self.fit_property("X", "hasna", "y") is expected["y"].hasnans is False, how
            assert_not_derivable(lambda: self.fit_property("X", "value_counts", "y"), guarantee_prefix="DF-0105")

    def test_aligns_default_indexes_of_different_lengths(self):
        data = load(_MIXED)[["x1", "x2", "color"]]
        long_labels = pandas.concat([load(_LABELS), load(_LABELS)], ignore_index=True)
        statements = 'L = pandas.concat([labels, labels], ignore_index=True)\nX = X.join(L, how="{how}")'
        for how in ["left", "right", "inner", "outer"]:
            expected = data.join(long_labels, how=how)
            self._walk(statements.format(how=how))
            assert self.fit_property("X", "row_count") == len(expected), how
            assert self.fit_property("X", "index_lineage") == Range(length=len(expected)), how
            assert self.fit_property("X", "hasna", "x2") == expected["x2"].hasnans, how
            assert self.fit_property("X", "hasna", "y") == expected["y"].hasnans, how
            if how in ("right", "outer"):
                # Every row of the shorter frame is kept, and the added rows are missing values.
                assert self.fit_property("X", "value_counts", "color") == expected["color"].value_counts().to_dict(), how
            if how in ("left", "inner"):
                # Only an unknown subset of the rows of the longer frame is kept.
                assert_not_derivable(lambda: self.fit_property("X", "nunique", "y"), guarantee_prefix="DF-0105")

    def test_joins_a_sample_with_the_frame_it_was_drawn_from(self):
        self._walk('Z = X.sample(n=100)\nZ = Z[["x2"]]\nX = X.join(Z, rsuffix="_sample")')
        data = load(_MIXED)[["x1", "x2", "color"]]
        expected = data.join(data[["x2"]].sample(n=100, random_state=0), rsuffix="_sample")
        assert self.fit_property("X", "columns") == list(expected.columns)
        assert self.fit_property("X", "row_count") == len(expected)
        assert self.fit_property("X", "value_counts", "color") == expected["color"].value_counts().to_dict()
        # The sample is a subset of the frame, so the rows that it lacks have missing values.
        assert self.fit_property("X", "hasna", "x2_sample") is expected["x2_sample"].hasnans is True

    def test_keeps_the_rows_of_the_frame_in_a_left_join_with_an_unrelated_tracked_index(self):
        statements = 'Z = records.set_index("id")\nZ = Z[["weight"]]\nX = X.join(Z, how="{how}")'
        data = load(_MIXED)[["x1", "x2", "color"]]
        self._walk_with_records(statements.format(how="left"))
        assert self.fit_property("X", "columns") == ["x1", "x2", "color", "weight"]
        assert self.fit_property("X", "row_count") == len(data)
        assert self.fit_property("X", "index_lineage") == Range(length=len(data))
        assert self.fit_property("X", "value_counts", "color") == data["color"].value_counts().to_dict()
        # Which index entries of the other frame match is not known.
        assert_not_derivable(lambda: self.fit_property("X", "hasna", "weight"), guarantee_prefix="DF-0105")
        self._walk_with_records(statements.format(how="inner"))
        assert_not_derivable(lambda: self.fit_property("X", "row_count"), guarantee_prefix="DF-0073")
        assert_not_derivable(lambda: self.fit_property("X", "nunique", "color"), guarantee_prefix="DF-0105")

    def _walk_with_records(self, statements: str) -> None:
        self.walk_body(
            f'X = data[["x1", "x2", "color"]]\n{statements}\ny = labels["y"]',
            data=_MIXED,
            labels=_LABELS,
            records=_RECORDS,
        )

    def test_rejects_rows_of_frames_with_unknown_indexes(self):
        self._walk('Z = X.sample(n=20000, replace=True)\nZ = Z[["x2"]]\nX = X.join(Z, rsuffix="_sample")')
        assert self.fit_property("X", "columns") == ["x1", "x2", "color", "x2_sample"]
        # Repeated index entries of the other frame repeat the rows of the frame.
        assert_not_derivable(lambda: self.fit_property("X", "row_count"), guarantee_prefix="DF-0073")
        assert_not_derivable(lambda: self.fit_property("X", "nunique", "x1"), guarantee_prefix="DF-0105")
        assert self.fit_property("X", "index_lineage") == Unknown()

    def test_joins_on_a_key_column_like_a_left_merge(self):
        records = load(_RECORDS)
        lookup = load(_UNIQUE_LOOKUP).set_index("key")
        expected = records.join(lookup, on="key")
        self.walk_body(
            'U = lookup.set_index("key")\nX = records.join(U, on="key")\ny = X["weight"]',
            records=_RECORDS,
            lookup=_UNIQUE_LOOKUP,
        )
        assert self.fit_property("X", "columns") == list(expected.columns)
        assert self.fit_property("X", "row_count") == len(expected) == len(records)
        assert self.fit_property("X", "index_lineage") == Range(length=len(records))
        assert self.fit_property("X", "value_counts", "key") == expected["key"].value_counts().to_dict()
        assert_not_derivable(lambda: self.fit_property("X", "nunique", "score"), guarantee_prefix="DF-0105")
        lineage = self.fit_property("X", "index_lineage")
        assert not isinstance(lineage, SameAs)

    def test_rejects_overlapping_columns_without_suffixes(self):
        self._walk('Z = X[["x2"]]\nX = X.join(Z)')
        assert_caused_by(lambda: self.fit_property("X", "columns"), ValueError)
        self._walk('Z = X[["x2"]]\nX = X.join(Z, lsuffix="_l", rsuffix="_r")')
        assert self.fit_property("X", "columns") == ["x1", "x2_l", "color", "x2_r"]
        # Equal indexes align the rows, so every column keeps its statistics.
        assert self.fit_property("X", "hasna", "x2_r") == load(_MIXED)["x2"].hasnans
        assert_caused_by(lambda: self.fit_property("X", "spearman", "x1"), GuaranteeNotDerivableError)
