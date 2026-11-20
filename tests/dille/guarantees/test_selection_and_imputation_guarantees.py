"""
Specifications of the guarantees of scikit-learn's feature selectors, row-sampling utilities, and imputers, and of
`numpy.column_stack` and `numpy.where`, compared with the values that the libraries calculate.
"""

import numpy
import pandas
import pytest
import sklearn.feature_selection
import sklearn.impute
import sklearn.linear_model
import sklearn.utils

from dille.guarantees.guarantee_not_implemented_error import GuaranteeNotImplementedError
from tests.dille.guarantees.guarantee_test_util import (
    FitArgumentTestCase,
    assert_caused_by,
    assert_not_derivable,
    load,
)

_NUMERIC = "numeric_uniform_dataset"
_MISSING = "numeric_dataset_with_missing_values"
_MIXED = "mixed_dataset_with_missing_values"
_LABELS = "binary_labels"
_FEATURES = ["x1", "x2", "x3", "x4"]


class TestFeatureSelectorGuarantees(FitArgumentTestCase):
    def _walk_selector(self, selector: str, *, method: str = "fit_transform", data: str = _NUMERIC) -> None:
        self.walk_body(
            f"""
            X = data[{_FEATURES!r}]
            y = labels["y"]
            selector = {selector}
            X = selector.{method}(X, y)
            """,
            data=data,
            labels=_LABELS,
        )

    def _expected_shape(self, selector) -> tuple[int, int]:
        data = load(_NUMERIC)[_FEATURES]
        selected = selector.fit_transform(data, load(_LABELS)["y"])
        return selected.shape

    @pytest.mark.parametrize(
        ("source", "selector"),
        [
            ("sklearn.feature_selection.SelectKBest(k=2)", sklearn.feature_selection.SelectKBest(k=2)),
            ('sklearn.feature_selection.SelectKBest(k="all")', sklearn.feature_selection.SelectKBest(k="all")),
            ("sklearn.feature_selection.SelectKBest()", sklearn.feature_selection.SelectKBest()),
            (
                "sklearn.feature_selection.RFE(sklearn.linear_model.LogisticRegression())",
                sklearn.feature_selection.RFE(sklearn.linear_model.LogisticRegression()),
            ),
            (
                "sklearn.feature_selection.RFE(sklearn.linear_model.LogisticRegression(), n_features_to_select=3)",
                sklearn.feature_selection.RFE(sklearn.linear_model.LogisticRegression(), n_features_to_select=3),
            ),
            (
                "sklearn.feature_selection.RFE(sklearn.linear_model.LogisticRegression(), n_features_to_select=0.3)",
                sklearn.feature_selection.RFE(sklearn.linear_model.LogisticRegression(), n_features_to_select=0.3),
            ),
        ],
    )
    def test_calculates_the_structure_from_explicit_arguments(self, source: str, selector) -> None:
        self._walk_selector(source)
        expected_shape = self._expected_shape(selector)
        assert self.fit_property("X", "shape") == expected_shape, source
        assert self.fit_property("X", "column_count") == expected_shape[1], source
        assert self.fit_property("X", "row_count") == expected_shape[0], source

    def test_propagates_every_column_and_its_statistics(self) -> None:
        self._walk_selector("sklearn.feature_selection.SelectKBest(k=2)", data=_MISSING)
        data = load(_MISSING)
        # Design decision (feature selection): `len(columns)` differs from `column_count`.
        assert self.fit_property("X", "columns") == _FEATURES
        assert self.fit_property("X", "column_count") == 2
        assert self.fit_property("X", "nunique", "x3") == data["x3"].nunique()
        assert self.fit_property("X", "hasna", "x1") is True
        spearman = self.fit_property("X", "spearman", "x2")
        assert spearman["x3"] == pytest.approx(data["x2"].corr(data["x3"], method="spearman"))

    def test_structure_with_a_computed_count_is_not_derivable(self) -> None:
        self.walk_body(
            f"""
            X = data[{_FEATURES!r}]
            y = labels["y"]
            k = len(X.columns) // 2
            selector = sklearn.feature_selection.SelectKBest(k=k)
            X = selector.fit_transform(X, y)
            """,
            data=_NUMERIC,
            labels=_LABELS,
        )
        assert_not_derivable(lambda: self.fit_property("X", "column_count"), guarantee_prefix="SKB-0003")
        assert self.fit_property("X", "columns") == _FEATURES

    def test_transform_after_fit(self) -> None:
        self.walk_body(
            f"""
            X = data[{_FEATURES!r}]
            y = labels["y"]
            selector = sklearn.feature_selection.SelectKBest(k=3)
            _ = selector.fit(X, y)
            X = selector.transform(X)
            names = selector.get_feature_names_out()
            """,
            data=_NUMERIC,
            labels=_LABELS,
        )
        assert self.fit_property("X", "column_count") == 3
        assert self.fit_property("X", "columns") == _FEATURES

    def test_select_from_model_with_max_features(self) -> None:
        self.walk_body(
            f"""
            X = data[{_FEATURES!r}]
            y = labels["y"]
            selector = sklearn.feature_selection.SelectFromModel(
                sklearn.linear_model.LogisticRegression(), max_features=2, threshold=-numpy.inf
            )
            _ = selector.fit(X, y)
            X = selector.transform(X)
            """,
            data=_NUMERIC,
            labels=_LABELS,
        )
        assert self.fit_property("X", "column_count") == 2
        assert self.fit_property("X", "shape") == (10000, 2)
        assert self.fit_property("X", "columns") == _FEATURES

    def test_select_from_model_with_a_threshold_is_not_derivable(self) -> None:
        self.walk_body(
            f"""
            X = data[{_FEATURES!r}]
            y = labels["y"]
            selector = sklearn.feature_selection.SelectFromModel(sklearn.linear_model.LogisticRegression())
            _ = selector.fit(X, y)
            X = selector.transform(X)
            """,
            data=_NUMERIC,
            labels=_LABELS,
        )
        assert_not_derivable(lambda: self.fit_property("X", "column_count"), guarantee_prefix="SFM-0003")
        assert self.fit_property("X", "columns") == _FEATURES


class TestRowSamplingUtilityGuarantees(FitArgumentTestCase):
    def test_resample_propagates_statistics(self) -> None:
        self.walk_body(
            """
            X = data[["x1", "x2"]]
            y = labels["y"]
            X, y = sklearn.utils.resample(X, y, n_samples=10)
            """,
            data=_MISSING,
            labels=_LABELS,
        )
        data = load(_MISSING)
        assert self.fit_property("X", "columns") == ["x1", "x2"]
        assert self.fit_property("X", "hasna", "x1") is True
        assert self.fit_property("X", "nunique", "x2") == data["x2"].nunique()
        assert self.fit_property("y", "value_counts", "y") == load(_LABELS)["y"].value_counts().to_dict()
        # The structure follows from `n_samples` only, so `nunique` exceeds `row_count`.
        assert self.fit_property("X", "shape") == (10, 2)
        assert self.fit_property("y", "row_count") == 10
        assert self.fit_property("X", "nunique", "x2") > self.fit_property("X", "row_count")

    def test_resample_keeps_the_row_count_by_default(self) -> None:
        self.walk_body(
            """
            X = data[["x1", "x2"]]
            X = sklearn.utils.resample(X)
            y = labels["y"]
            """,
            data=_NUMERIC,
            labels=_LABELS,
        )
        assert self.fit_property("X", "shape") == sklearn.utils.resample(load(_NUMERIC)[["x1", "x2"]]).shape

    def test_resample_with_a_computed_count_is_not_derivable(self) -> None:
        self.walk_body(
            """
            X = data[["x1", "x2"]]
            size = len(X) // 2
            X = sklearn.utils.resample(X, n_samples=size)
            y = labels["y"]
            """,
            data=_NUMERIC,
            labels=_LABELS,
        )
        assert_not_derivable(lambda: self.fit_property("X", "row_count"), guarantee_prefix="RES-0003")

    def test_shuffle_keeps_everything(self) -> None:
        self.walk_body(
            """
            X = data[["x1", "x2"]]
            y = labels["y"]
            X, y = sklearn.utils.shuffle(X, y)
            """,
            data=_MISSING,
            labels=_LABELS,
        )
        data = load(_MISSING)
        assert self.fit_property("X", "columns") == ["x1", "x2"]
        assert self.fit_property("X", "shape") == (10000, 2)
        assert self.fit_property("X", "value_counts", "x2") == data["x2"].value_counts().to_dict()
        assert self.fit_property("X", "hasna", "x1") is True
        assert self.fit_property("y", "nunique", "y") == 2


class TestMultivariateImputerGuarantees(FitArgumentTestCase):
    def _walk_imputer(self, imputer: str, *, columns: list[str], method: str = "fit_transform") -> None:
        self.walk_body(
            f"""
            X = data[{columns!r}]
            y = labels["y"]
            imputer = {imputer}
            X = imputer.{method}(X)
            """,
            extra_imports=("sklearn.experimental.enable_iterative_imputer",),
            data=_MIXED,
            labels=_LABELS,
        )

    @pytest.mark.parametrize(
        "imputer", ["sklearn.impute.KNNImputer()", "sklearn.impute.IterativeImputer(max_iter=2)"]
    )
    def test_imputes_every_missing_value(self, imputer: str) -> None:
        self._walk_imputer(imputer, columns=["x1", "x2", "x3"])
        assert self.fit_property("X", "columns") == ["x1", "x2", "x3"]
        assert self.fit_property("X", "shape") == (10000, 3)
        assert self.fit_property("X", "hasna", "x1") is False
        assert self.fit_property("X", "nunique", "x3") == load(_MIXED)["x3"].nunique()
        prefix = "KNN" if "KNN" in imputer else "IIM"
        assert_not_derivable(lambda: self.fit_property("X", "nunique", "x1"), guarantee_prefix=f"{prefix}-0004")
        assert_not_derivable(lambda: self.fit_property("X", "spearman", "x3"), guarantee_prefix=f"{prefix}-0006")

    def test_complete_input_keeps_correlations(self) -> None:
        self._walk_imputer("sklearn.impute.KNNImputer()", columns=["x3"])
        assert self.fit_property("X", "spearman", "x3")["x3"] == pytest.approx(1.0)

    def test_drops_empty_features(self) -> None:
        self.walk_body(
            """
            X = data[["x1", "x2", "x3"]]
            X = X.reindex(columns=["x1", "empty", "x3"])
            y = labels["y"]
            imputer = sklearn.impute.KNNImputer()
            X = imputer.fit_transform(X)
            """,
            data=_MIXED,
            labels=_LABELS,
        )
        assert self.fit_property("X", "columns") == ["x1", "x3"]
        assert self.fit_property("X", "column_count") == 2

    def test_missing_indicators_are_not_supported(self) -> None:
        self._walk_imputer("sklearn.impute.KNNImputer(add_indicator=True)", columns=["x1", "x3"])
        assert_caused_by(lambda: self.fit_property("X", "columns"), GuaranteeNotImplementedError)


class TestSimpleImputerValueCounts(FitArgumentTestCase):
    @pytest.mark.parametrize(
        ("arguments", "keywords"),
        [
            ('strategy="mean"', dict(strategy="mean")),
            ('strategy="median"', dict(strategy="median")),
            ('strategy="most_frequent"', dict(strategy="most_frequent")),
            ('strategy="constant", fill_value=7', dict(strategy="constant", fill_value=7)),
            ('strategy="constant"', dict(strategy="constant")),
        ],
    )
    def test_adds_the_fill_value(self, arguments: str, keywords: dict) -> None:
        self.walk_body(
            f"""
            X = data[["x1", "x2", "x3"]]
            y = labels["y"]
            imputer = sklearn.impute.SimpleImputer({arguments})
            X = imputer.fit_transform(X)
            """,
            data=_MIXED,
            labels=_LABELS,
        )
        data = load(_MIXED)[["x1", "x2", "x3"]]
        imputed = pandas.DataFrame(sklearn.impute.SimpleImputer(**keywords).fit_transform(data), columns=data.columns)
        for column in ["x1", "x3"]:
            expected = imputed[column].value_counts().to_dict()
            actual = self.fit_property("X", "value_counts", column)
            assert sorted(actual.values()) == sorted(expected.values()), (arguments, column)
            assert sorted(actual) == pytest.approx(sorted(expected)), (arguments, column)
            assert self.fit_property("X", "nunique", column) == imputed[column].nunique(), (arguments, column)

    def test_most_frequent_imputes_categories(self) -> None:
        self.walk_body(
            """
            X = data[["color", "size"]]
            y = labels["y"]
            imputer = sklearn.impute.SimpleImputer(strategy="most_frequent")
            X = imputer.fit_transform(X)
            """,
            data=_MIXED,
            labels=_LABELS,
        )
        data = load(_MIXED)[["color", "size"]]
        imputed = pandas.DataFrame(
            sklearn.impute.SimpleImputer(strategy="most_frequent").fit_transform(data), columns=data.columns
        )
        assert self.fit_property("X", "value_counts", "color") == imputed["color"].value_counts().to_dict()


class TestNumpyGuarantees(FitArgumentTestCase):
    def test_column_stack_labels_one_dimensional_inputs(self) -> None:
        self.walk_body(
            """
            frame = data[["x1", "x2"]]
            column = data["x3"]
            X = numpy.column_stack([frame, column])
            y = labels["y"]
            """,
            data=_MISSING,
            labels=_LABELS,
        )
        data = load(_MISSING)
        assert self.fit_property("X", "columns") == ["x1", "x2", "x3"]
        assert self.fit_property("X", "nunique", "x3") == data["x3"].nunique()
        assert self.fit_property("X", "hasna", "x1") is True
        assert_not_derivable(lambda: self.fit_property("X", "spearman", "x1"), guarantee_prefix="NA-0010")

    def test_where_keeps_the_columns_of_its_condition(self) -> None:
        self.walk_body(
            """
            frame = data[["x1"]]
            X = numpy.where(frame > 0, 1, 0)
            y = labels["y"]
            """,
            data=_NUMERIC,
            labels=_LABELS,
        )
        assert self.fit_property("X", "columns") == ["x1"]
        for property_name in ["nunique", "hasna", "spearman"]:
            assert_not_derivable(lambda: self.fit_property("X", property_name, "x1"), guarantee_prefix="NA-0012")

    def test_where_with_only_a_condition_is_not_tabular(self) -> None:
        self.walk_body(
            """
            frame = data[["x1"]]
            X = numpy.where(frame > 0)
            y = labels["y"]
            """,
            data=_NUMERIC,
            labels=_LABELS,
        )
        assert_caused_by(lambda: self.fit_property("X", "columns"), ValueError)


def test_numpy_where_returns_the_broadcast_shape() -> None:
    # Grounds the guarantee: the 3-argument form keeps the condition's shape.
    data = load(_NUMERIC)[["x1"]]
    assert numpy.where(data > 0, 1, 0).shape == data.shape
