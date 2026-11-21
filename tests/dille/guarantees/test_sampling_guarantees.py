"""Specifications of the guarantees of the imbalanced-learn samplers, including the design decision on sampling."""

import imblearn
import imblearn.combine
import imblearn.over_sampling
import imblearn.under_sampling
import numpy
import pandas
import pytest

from dille.guarantees.definitions.imbalanced_learn.util import resample_class_counts
from dille.guarantees.guarantee_not_implemented_error import GuaranteeNotImplementedError
from tests.dille.guarantees.guarantee_test_util import FitArgumentTestCase, assert_caused_by, assert_not_derivable, load

_FEATURES = ["x1", "x2", "x97"]


def _features() -> pandas.DataFrame:
    features = load("numeric_uniform_dataset")[_FEATURES]
    return features


def _labels(key: str = "imbalanced_binary_labels") -> pandas.Series:
    labels = load(key)["y"]
    return labels


class _SamplerTestCase(FitArgumentTestCase):
    def _walk_sampler(
        self,
        sampler: str,
        *,
        labels: str = "imbalanced_binary_labels",
        data: str = "numeric_uniform_dataset",
        method: str = "fit_resample",
    ) -> None:
        self.walk_body(
            f"""
            X = data[{_FEATURES!r}]
            y = labels["y"]
            sampler = {sampler}
            X, y = sampler.{method}(X, y)
            """,
            data=data,
            labels=labels,
        )

    def _assert_inherits_feature_statistics(self) -> None:
        """Design decision (sampling): the statistics of `X` are those of the input."""
        features = _features()
        assert self.fit_property("X", "columns") == _FEATURES
        for column in _FEATURES:
            assert self.fit_property("X", "nunique", column) == features[column].nunique(), column
            assert self.fit_property("X", "value_counts", column) == features[column].value_counts().to_dict(), column
            # The subscript that selects the features keeps the correlations with every column of the dataset.
            spearman = self.fit_property("X", "spearman", column)
            expected_spearman = {other: features[column].corr(features[other], method="spearman") for other in _FEATURES}
            assert {other: spearman[other] for other in _FEATURES} == pytest.approx(expected_spearman), column


class TestUnderSamplerGuarantees(_SamplerTestCase):
    @pytest.mark.parametrize(
        ("sampler_source", "sampler"),
        [
            ("imblearn.under_sampling.RandomUnderSampler()", imblearn.under_sampling.RandomUnderSampler()),
            (
                "imblearn.under_sampling.RandomUnderSampler(sampling_strategy=0.5)",
                imblearn.under_sampling.RandomUnderSampler(sampling_strategy=0.5),
            ),
            (
                'imblearn.under_sampling.RandomUnderSampler(sampling_strategy="majority")',
                imblearn.under_sampling.RandomUnderSampler(sampling_strategy="majority"),
            ),
            (
                "imblearn.under_sampling.RandomUnderSampler(sampling_strategy={0: 3000, 1: 1500})",
                imblearn.under_sampling.RandomUnderSampler(sampling_strategy={0: 3000, 1: 1500}),
            ),
            ("imblearn.under_sampling.NearMiss()", imblearn.under_sampling.NearMiss()),
            ("imblearn.under_sampling.NearMiss(version=2)", imblearn.under_sampling.NearMiss(version=2)),
        ],
    )
    def test_calculates_resampled_label_counts(self, sampler_source: str, sampler) -> None:
        self._walk_sampler(sampler_source)
        _, resampled_labels = sampler.fit_resample(_features(), _labels())
        assert self.fit_property("y", "value_counts", "y") == resampled_labels.value_counts().to_dict()
        assert self.fit_property("y", "nunique", "y") == resampled_labels.nunique()
        assert self.fit_property("X", "row_count") == len(resampled_labels)
        assert self.fit_property("X", "shape") == (len(resampled_labels), len(_FEATURES))
        assert self.fit_property("y", "row_count") == len(resampled_labels)

    @pytest.mark.parametrize(
        "sampler_source",
        [
            "imblearn.under_sampling.RandomUnderSampler()",
            "imblearn.under_sampling.NearMiss(version=3)",
            "imblearn.under_sampling.TomekLinks()",
        ],
    )
    def test_propagates_feature_statistics(self, sampler_source: str) -> None:
        self._walk_sampler(sampler_source)
        self._assert_inherits_feature_statistics()
        # `len(columns)` and `column_count` agree here, as nothing is selected along the columns.
        assert self.fit_property("X", "column_count") == len(_FEATURES)

    def test_nunique_may_exceed_row_count(self) -> None:
        # The design decision propagates `nunique`, while the rows follow the resampling.
        self._walk_sampler("imblearn.under_sampling.RandomUnderSampler(sampling_strategy={0: 5, 1: 5})")
        assert self.fit_property("X", "row_count") == 10
        assert self.fit_property("X", "nunique", "x1") == _features()["x1"].nunique()
        assert self.fit_property("X", "nunique", "x1") > self.fit_property("X", "row_count")

    def test_random_under_sampler_propagates_missing_values(self) -> None:
        self.walk_body(
            """
            X = data[["x1", "x2"]]
            y = labels["y"]
            sampler = imblearn.under_sampling.RandomUnderSampler()
            X, y = sampler.fit_resample(X, y)
            """,
            data="numeric_dataset_with_missing_values",
            labels="imbalanced_binary_labels",
        )
        assert self.fit_property("X", "hasna", "x1") is True
        assert self.fit_property("X", "hasna", "x2") is False
        assert self.fit_property("y", "hasna", "y") is False

    @pytest.mark.parametrize("sampler", ["NearMiss()", "TomekLinks()"])
    def test_nearest_neighbour_samplers_reject_missing_values(self, sampler: str) -> None:
        self.walk_body(
            f"""
            X = data[["x1", "x2"]]
            y = labels["y"]
            sampler = imblearn.under_sampling.{sampler}
            X, y = sampler.fit_resample(X, y)
            """,
            data="numeric_dataset_with_missing_values",
            labels="imbalanced_binary_labels",
        )
        assert self.fit_property("X", "hasna", "x1") is False

    @pytest.mark.parametrize("sampler", ["TomekLinks()", "NearMiss(version=3)"])
    def test_counts_of_neighbour_based_selection_are_not_derivable(self, sampler: str) -> None:
        self._walk_sampler(f"imblearn.under_sampling.{sampler}")
        for property_name in ["row_count", "shape"]:
            assert_not_derivable(lambda: self.fit_property("X", property_name), guarantee_prefix="US-0007")
        for property_name in ["value_counts", "nunique"]:
            assert_not_derivable(lambda: self.fit_property("y", property_name, "y"), guarantee_prefix="US-0008")

    def test_supports_the_legacy_fit_sample_alias(self) -> None:
        self._walk_sampler("imblearn.under_sampling.RandomUnderSampler()", method="fit_sample")
        _, resampled_labels = imblearn.under_sampling.RandomUnderSampler().fit_resample(_features(), _labels())
        assert self.fit_property("y", "value_counts", "y") == resampled_labels.value_counts().to_dict()
        assert self.fit_property("X", "columns") == _FEATURES


class TestRandomOverSamplerDesignDecision(_SamplerTestCase):
    def test_propagates_feature_statistics(self) -> None:
        self._walk_sampler("imblearn.over_sampling.RandomOverSampler()")
        self._assert_inherits_feature_statistics()

    def test_feature_statistics_with_shrinkage_are_not_derivable(self) -> None:
        self._walk_sampler("imblearn.over_sampling.RandomOverSampler(shrinkage=1.0)")
        for property_name in ["nunique", "value_counts", "spearman"]:
            assert_not_derivable(lambda: self.fit_property("X", property_name, "x1"), guarantee_prefix="ROS-0006")
        # Shrinkage only perturbs `X`, so the classes are retained.
        assert self.fit_property("y", "nunique", "y") == 2

    def test_resolves_tied_minority_classes_by_label_order(self) -> None:
        labels = pandas.Series([0] * 50 + [1] * 30 + [2] * 30)
        features = pandas.DataFrame(dict(a=numpy.arange(len(labels), dtype=float)))
        sampler = imblearn.over_sampling.RandomOverSampler(sampling_strategy="minority")
        _, resampled = sampler.fit_resample(features, labels)
        counts = resample_class_counts({2: 30, 0: 50, 1: 30}, strategy="minority", sampling_type="over-sampling")
        assert counts == resampled.value_counts().to_dict()


class TestSmoteGuarantees(_SamplerTestCase):
    @pytest.mark.parametrize(
        ("sampler_source", "sampler"),
        [
            ("imblearn.over_sampling.SMOTE()", imblearn.over_sampling.SMOTE()),
            (
                "imblearn.over_sampling.SMOTE(sampling_strategy=0.55)",
                imblearn.over_sampling.SMOTE(sampling_strategy=0.55),
            ),
        ],
    )
    def test_calculates_resampled_label_counts(self, sampler_source: str, sampler) -> None:
        self._walk_sampler(sampler_source)
        _, resampled_labels = sampler.fit_resample(_features(), _labels())
        assert self.fit_property("y", "value_counts", "y") == resampled_labels.value_counts().to_dict()
        assert self.fit_property("y", "nunique", "y") == 2
        assert self.fit_property("X", "shape") == (len(resampled_labels), len(_FEATURES))
        assert self.fit_property("X", "columns") == _FEATURES

    @pytest.mark.parametrize("sampler", ["SMOTE()", "ADASYN()", "BorderlineSMOTE()", "SVMSMOTE()"])
    def test_feature_statistics_are_not_derivable(self, sampler: str) -> None:
        # The design decision on sampling does not apply to synthetic samples.
        self._walk_sampler(f"imblearn.over_sampling.{sampler}")
        assert self.fit_property("X", "columns") == _FEATURES
        assert self.fit_property("X", "hasna", "x1") is False
        for property_name in ["nunique", "value_counts", "spearman"]:
            assert_not_derivable(lambda: self.fit_property("X", property_name, "x1"), guarantee_prefix="SMO-0007")

    @pytest.mark.parametrize("sampler", ["ADASYN()", "BorderlineSMOTE()", "SVMSMOTE()"])
    def test_counts_of_geometry_dependent_samplers_are_not_derivable(self, sampler: str) -> None:
        self._walk_sampler(f"imblearn.over_sampling.{sampler}")
        assert_not_derivable(lambda: self.fit_property("X", "row_count"), guarantee_prefix="SMO-0008")
        assert_not_derivable(lambda: self.fit_property("y", "value_counts", "y"), guarantee_prefix="SMO-0009")
        assert self.fit_property("y", "nunique", "y") == 2

    def test_smote_rejects_missing_values(self) -> None:
        self.walk_body(
            """
            X = data[["x1", "x2"]]
            y = labels["y"]
            sampler = imblearn.over_sampling.SMOTE()
            X, y = sampler.fit_resample(X, y)
            """,
            data="numeric_dataset_with_missing_values",
            labels="imbalanced_binary_labels",
        )
        assert self.fit_property("X", "hasna", "x1") is False

    def test_smotenc_keeps_missing_categorical_values(self) -> None:
        self.walk_body(
            """
            X = data[["x3", "color"]]
            y = labels["y"]
            sampler = imblearn.over_sampling.SMOTENC(categorical_features=[1])
            X, y = sampler.fit_resample(X, y)
            """,
            data="mixed_dataset_with_missing_values",
            labels="imbalanced_binary_labels",
        )
        assert self.fit_property("X", "hasna", "color") is True
        assert self.fit_property("X", "hasna", "x3") is False
        assert self.fit_property("y", "hasna", "y") is False

    def test_smote_tomek_is_not_derivable(self) -> None:
        self._walk_sampler("imblearn.combine.SMOTETomek()")
        assert self.fit_property("X", "columns") == _FEATURES
        assert self.fit_property("X", "hasna", "x1") is False
        assert_not_derivable(lambda: self.fit_property("X", "row_count"), guarantee_prefix="SMT-0003")
        assert_not_derivable(lambda: self.fit_property("X", "spearman", "x1"), guarantee_prefix="SMT-0003")
        assert_not_derivable(lambda: self.fit_property("y", "value_counts", "y"), guarantee_prefix="SMT-0003")

    def test_supports_the_legacy_fit_sample_alias(self) -> None:
        self._walk_sampler("imblearn.over_sampling.SMOTE()", method="fit_sample")
        _, resampled_labels = imblearn.over_sampling.SMOTE().fit_resample(_features(), _labels())
        assert self.fit_property("X", "columns") == _FEATURES
        assert self.fit_property("y", "value_counts", "y") == resampled_labels.value_counts().to_dict()


class TestFunctionSamplerGuarantees(_SamplerTestCase):
    def test_identity_inherits_everything(self) -> None:
        self._walk_sampler("imblearn.FunctionSampler()")
        features = _features()
        self._assert_inherits_feature_statistics()
        assert self.fit_property("X", "row_count") == len(features)
        assert self.fit_property("y", "value_counts", "y") == _labels().value_counts().to_dict()
        assert self.fit_property("X", "hasna", "x1") is False

    def test_validation_rejects_missing_values(self) -> None:
        for arguments, expected in [("", False), ("validate=False", True)]:
            self.walk_body(
                f"""
                X = data[["x1", "x2"]]
                y = labels["y"]
                sampler = imblearn.FunctionSampler({arguments})
                X, y = sampler.fit_resample(X, y)
                """,
                data="numeric_dataset_with_missing_values",
                labels="imbalanced_binary_labels",
            )
            assert self.fit_property("X", "hasna", "x1") is expected, arguments

    def test_arbitrary_functions_are_not_derivable(self) -> None:
        self._walk_sampler("imblearn.FunctionSampler(func=numpy.flip)")
        for property_name in ["columns", "row_count", "shape"]:
            assert_not_derivable(lambda: self.fit_property("X", property_name), guarantee_prefix="FS-0003")
        assert_not_derivable(lambda: self.fit_property("X", "hasna", "x1"), guarantee_prefix="FS-0003")


def test_resample_class_counts_mirrors_imbalanced_learn() -> None:
    labels = pandas.Series([0] * 100 + [1] * 60 + [2] * 40 + [3] * 40)
    features = pandas.DataFrame(dict(a=numpy.arange(len(labels), dtype=float)))
    class_counts = labels.value_counts().to_dict()
    for strategy in ["auto", "majority", "not minority", "not majority", "all", {0: 50, 1: 30}]:
        sampler = imblearn.under_sampling.RandomUnderSampler(sampling_strategy=strategy)
        _, resampled = sampler.fit_resample(features, labels)
        counts = resample_class_counts(class_counts, strategy=strategy, sampling_type="under-sampling")
        assert counts == resampled.value_counts().to_dict(), strategy
    for strategy in ["auto", "minority", "not minority", "not majority", "all", {2: 70}]:
        sampler = imblearn.over_sampling.RandomOverSampler(sampling_strategy=strategy)
        _, resampled = sampler.fit_resample(features, labels)
        counts = resample_class_counts(class_counts, strategy=strategy, sampling_type="over-sampling")
        assert counts == resampled.value_counts().to_dict(), strategy
    with pytest.raises(ValueError):
        resample_class_counts(class_counts, strategy="minority", sampling_type="under-sampling")
    with pytest.raises(GuaranteeNotImplementedError):
        resample_class_counts(class_counts, strategy=["a"], sampling_type="under-sampling")
