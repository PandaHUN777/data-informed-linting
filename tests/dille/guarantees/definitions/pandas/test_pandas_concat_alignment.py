"""
Specifications of the guarantees of `pandas.concat` that depend on how the rows of its inputs relate: column-wise
concatenation aligns the rows on their indexes (see `index_lineage`). Compared with the values that pandas calculates.
"""

import pandas
import sklearn.model_selection
import sklearn.preprocessing

from dille.guarantees.calculators.index_lineage import Range, SubsetOf, Unknown
from tests.dille.guarantees.guarantee_test_util import FitArgumentTestCase, assert_not_derivable, load

_MIXED = "mixed_dataset_with_missing_values"
_LABELS = "binary_labels"


class TestColumnwiseConcatenation(FitArgumentTestCase):
    def _walk(self, statements: str) -> None:
        self.walk_body(f'X = data[["x1", "x2", "x3", "color"]]\n{statements}\ny = labels["y"]', data=_MIXED, labels=_LABELS)

    def _assert_statistics(self, expected: pandas.DataFrame, *, case: str) -> None:
        for column in expected.columns:
            assert self.fit_property("X", "nunique", column) == expected[column].nunique(), (case, column)
            assert self.fit_property("X", "value_counts", column) == expected[column].value_counts().to_dict(), (case, column)
            assert self.fit_property("X", "hasna", column) == expected[column].hasnans, (case, column)

    def test_concatenates_encoded_columns_of_the_same_frame_row_for_row(self):
        # `pd.concat([df.drop(columns="x"), pd.get_dummies(df["x"])], axis=1)`
        data = load(_MIXED)[["x1", "x2", "x3", "color"]]
        statements = (
            'A = X.drop(columns="color")\nC = X["color"]\nD = pandas.get_dummies(C)\nX = pandas.concat([A, D], axis=1{join})'
        )
        for join in ["", ', join="inner"']:
            expected = pandas.concat(
                [data.drop(columns="color"), pandas.get_dummies(data["color"])], axis=1, join="inner" if join else "outer"
            )
            self._walk(statements.format(join=join))
            assert self.fit_property("X", "columns") == list(expected.columns), join
            assert self.fit_property("X", "row_count") == len(expected), join
            assert self.fit_property("X", "shape") == expected.shape, join
            assert self.fit_property("X", "index_lineage") == Range(length=len(expected)), join
            self._assert_statistics(expected, case=join)
            if join:
                # An inner join that keeps every row keeps every statistic.
                assert self.fit_property("X", "mean", "x3") == expected["x3"].mean()
            assert_not_derivable(lambda: self.fit_property("X", "spearman", "x1"), guarantee_prefix="PD-0029")

    def test_aligns_default_indexes_of_different_lengths(self):
        data = load(_MIXED)[["x1", "x2", "x3", "color"]]
        long_labels = pandas.concat([load(_LABELS), load(_LABELS)], ignore_index=True)
        statements = 'L = pandas.concat([labels, labels], ignore_index=True)\nX = pandas.concat([X, L], axis=1, join="{join}")'
        for join in ["outer", "inner"]:
            expected = pandas.concat([data, long_labels], axis=1, join=join)
            self._walk(statements.format(join=join))
            assert self.fit_property("X", "row_count") == len(expected), join
            assert self.fit_property("X", "index_lineage") == Range(length=len(expected)), join
            for column in ["x3", "y"]:
                assert self.fit_property("X", "hasna", column) == expected[column].hasnans, (join, column)
            if join == "outer":
                self._assert_statistics(expected, case=join)
                continue
            # The longer input keeps an unknown subset of its rows.
            assert_not_derivable(lambda: self.fit_property("X", "nunique", "y"), guarantee_prefix="PD-0020")
            assert self.fit_property("X", "nunique", "x3") == expected["x3"].nunique()

    def test_rejects_rows_of_a_split_and_an_array_of_its_rows(self):
        # `pd.concat([X_train, pd.DataFrame(enc)], axis=1)`: the frame of the array has a new default index, whereas the
        # split keeps index entries of its frame, so pandas misaligns the rows and adds missing values.
        data = load(_MIXED)[["x2", "x3"]]
        X_train, _ = sklearn.model_selection.train_test_split(data, random_state=0)
        encoded = pandas.DataFrame(sklearn.preprocessing.StandardScaler().fit_transform(X_train), columns=["e2", "e3"])
        expected = pandas.concat([X_train, encoded], axis=1)
        assert len(expected) > len(X_train) and expected["e3"].hasnans
        statements = (
            'X = X[["x2", "x3"]]\nX, X_test = sklearn.model_selection.train_test_split(X)\n'
            "scaler = sklearn.preprocessing.StandardScaler()\nE = scaler.fit_transform(X)\n"
            'E = pandas.DataFrame(E, columns=["e2", "e3"])\n'
            "X = pandas.concat([X, E], axis=1{join})"
        )
        self._walk(statements.format(join=""))
        assert isinstance(self.fit_property("X", "index_lineage"), Unknown)
        assert_not_derivable(lambda: self.fit_property("X", "row_count"), guarantee_prefix="PD-0021")
        assert_not_derivable(lambda: self.fit_property("X", "hasna", "x3"), guarantee_prefix="PD-0028")
        self._walk(statements.format(join=', join="inner"'))
        assert_not_derivable(lambda: self.fit_property("X", "nunique", "x3"), guarantee_prefix="PD-0020")
        assert_not_derivable(lambda: self.fit_property("X", "row_count"), guarantee_prefix="PD-0021")
        assert isinstance(self.fit_property("X", "index_lineage"), SubsetOf)


class TestRowwiseConcatenation(FitArgumentTestCase):
    def test_calculates_missing_values_of_stacked_columns(self):
        data = load(_MIXED)
        for join in ["outer", "inner"]:
            expected = pandas.concat([data[["x1", "x3"]], data[["x3", "color"]]], join=join)
            self.walk_body(
                f'A = data[["x1", "x3"]]\nB = data[["x3", "color"]]\nX = pandas.concat([A, B], join="{join}")\ny = labels["y"]',
                data=_MIXED,
                labels=_LABELS,
            )
            for column in expected.columns:
                assert self.fit_property("X", "hasna", column) == expected[column].hasnans, (join, column)
            assert_not_derivable(lambda: self.fit_property("X", "spearman", "x3"), guarantee_prefix="PD-0029")
            assert self.fit_property("X", "index_lineage") == Unknown()
