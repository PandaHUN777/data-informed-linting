"""
Specifications for the first expanded guarantee groups.

Most tests walk a script whose final call is `LogisticRegression.fit`. A test-only
rule records the arguments of that call, after which the test resolves properties
of those arguments and compares them with values calculated by the real libraries.
The scripts are written in the normalized form consumed by ``walk_script``.
"""

from textwrap import dedent
from typing import Any, Optional

import astroid.nodes as nodes
import imblearn.over_sampling
import numpy
import pandas
import pytest
import sklearn.preprocessing

from dille.guarantees.calculator import GuaranteeSelectionError
from dille.rules.decorators import rule
from dille.rules.evaluator import RuleEvaluationContext
from tests.resources.resource_management import get_dataset_path
from tests.util.ast_node_finder import find_node, string_match
from tests.util.checker_test_case_with_args import DilleCheckerTestCase
from tests.util.regex_message_test import RegexMessageTest, assert_adds_messages, assert_not_adds_any_messages

_FIT_ENDPOINT = "sklearn.linear_model.LogisticRegression.fit"
_MISSING_FEATURES_RULE_PREFIX = "LR-0106"
_COLUMNS = ["x1", "x2", "x97"]

_FIT_ARGUMENTS: dict[str, nodes.NodeNG] = dict()


@rule(rule_id="TEST-GUARANTEE-OBSERVE", api_endpoint=_FIT_ENDPOINT, tags=["test"])
def observe_fit_arguments(context: RuleEvaluationContext) -> bool:
    kwargs = context.state.node_kwarg_resolver.get(context.call_node)
    _FIT_ARGUMENTS["X"] = kwargs.get("X")
    _FIT_ARGUMENTS["y"] = kwargs.get("y")
    # This rule only records the arguments; the tests make the assertions.
    return True


def _script(body: str, **datasets: str) -> str:
    """Prefixes the body with the imports and with `pandas.read_csv` calls for each `name=dataset_key`."""
    header = dedent("""
        import imblearn.over_sampling
        import numpy
        import pandas
        import sklearn.impute
        import sklearn.linear_model
        import sklearn.preprocessing
        """)
    loads = "".join(f'{name} = pandas.read_csv(r"{get_dataset_path(key)}")\n' for name, key in datasets.items())
    footer = dedent("""
        model = sklearn.linear_model.LogisticRegression()
        _ = model.fit(X, y)
        """)
    source = header + loads + dedent(body) + footer
    return source


def _load(dataset_key: str) -> pandas.DataFrame:
    data = pandas.read_csv(get_dataset_path(dataset_key))
    return data


class _FitArgumentTestCase(DilleCheckerTestCase):
    RUN_SAFE = False
    TARGET_RULES = ["TEST-GUARANTEE-OBSERVE"]
    TEST_RULES = [observe_fit_arguments]

    def fit_property(self, parameter: str, property_name: str, column_name: Optional[str] = None) -> Any:
        prop = self.checker.state.property_resolver.get_property(
            node=_FIT_ARGUMENTS[parameter], property=property_name, column_name=column_name
        )
        return prop


class TestSimpleImputerGuarantee(_FitArgumentTestCase):
    def test_removes_missing_values_and_preserves_structure(self):
        source = _script(
            """
            X = data[["x0", "x1", "x2"]]
            y = labels["y"]
            imputer = sklearn.impute.SimpleImputer(strategy="mean")
            X = imputer.fit_transform(X)
            """,
            data="numeric_dataset_with_missing_values",
            labels="binary_labels",
        )
        self.walk_script(source)
        assert self.fit_property("X", "hasna", "x1") is False
        assert self.fit_property("X", "row_count") == 10000
        assert self.fit_property("X", "column_count") == 3
        assert self.fit_property("X", "dtype", "x1") == "float64"

    def test_rejects_structure_with_missing_indicator(self):
        source = _script(
            """
            X = data[["x0", "x1", "x2"]]
            y = labels["y"]
            imputer = sklearn.impute.SimpleImputer(add_indicator=True)
            X = imputer.fit_transform(X)
            """,
            data="numeric_dataset_with_missing_values",
            labels="binary_labels",
        )
        self.walk_script(source)
        assert self.fit_property("X", "hasna", "x1") is False
        with pytest.raises(GuaranteeSelectionError):
            self.fit_property("X", "column_count")


class TestMissingDataRuleThroughTransformers(DilleCheckerTestCase):
    """End-to-end checks of how transformer guarantees affect an existing missing-data rule."""

    RUN_SAFE = False
    TARGET_RULES = [_MISSING_FEATURES_RULE_PREFIX]

    def test_allows_imputed_features(self):
        source = _script(
            """
            X = data[["x0", "x1", "x2"]]
            y = labels["y"]
            imputer = sklearn.impute.SimpleImputer()
            X = imputer.fit_transform(X)
            """,
            data="numeric_dataset_with_missing_values",
            labels="binary_labels",
        )
        self.walk_script(source)
        assert_not_adds_any_messages(self)

    def test_reports_missing_values_after_scaling(self):
        for scaler in ["StandardScaler", "RobustScaler", "MaxAbsScaler"]:
            source = _script(
                f"""
                X = data[["x0", "x1", "x2"]]
                y = labels["y"]
                scaler = sklearn.preprocessing.{scaler}()
                _ = scaler.fit(X)
                X = scaler.transform(X)
                """,
                data="numeric_dataset_with_missing_values",
                labels="binary_labels",
            )
            ast = self.walk_script(source)
            fit = find_node(ast.body, is_included_filter=string_match("model.fit"))
            assert_adds_messages(self, RegexMessageTest.from_node(f"{_MISSING_FEATURES_RULE_PREFIX}.*", fit.value))


class TestScalerGuarantees(_FitArgumentTestCase):
    """Scalers are fitted and applied to datasets with different distributions."""

    def _walk_scaler(self, scaler: str) -> None:
        source = _script(
            f"""
            X_fit = fit_data[["x1", "x2", "x97"]]
            X_eval = eval_data[["x1", "x2", "x97"]]
            y = labels["y"]
            scaler = sklearn.preprocessing.{scaler}()
            _ = scaler.fit(X_fit)
            X = scaler.transform(X_eval)
            """,
            fit_data="numeric_uniform_dataset",
            eval_data="numeric_unequally_scaled_dataset",
            labels="binary_labels",
        )
        self.walk_script(source)

    def _expected(self, scaler: Any) -> pandas.DataFrame:
        fitted = scaler.fit(_load("numeric_uniform_dataset")[_COLUMNS])
        scaled = fitted.transform(_load("numeric_unequally_scaled_dataset")[_COLUMNS])
        expected = pandas.DataFrame(scaled, columns=_COLUMNS)
        return expected

    def test_calculates_robust_scaler_statistics(self):
        self._walk_scaler("RobustScaler")
        expected = self._expected(sklearn.preprocessing.RobustScaler())
        for column in _COLUMNS:
            for property_name, value in self._statistics(expected[column]).items():
                assert self.fit_property("X", property_name, column) == pytest.approx(value), (column, property_name)
            assert self.fit_property("X", "dtype", column) == "float64"
        with pytest.raises(GuaranteeSelectionError):
            self.fit_property("X", "l2_norm", "x1")

    def test_calculates_max_abs_scaler_statistics(self):
        self._walk_scaler("MaxAbsScaler")
        expected = self._expected(sklearn.preprocessing.MaxAbsScaler())
        for column in _COLUMNS:
            statistics = self._statistics(expected[column])
            statistics["l2_norm"] = numpy.linalg.norm(expected[column])
            for property_name, value in statistics.items():
                assert self.fit_property("X", property_name, column) == pytest.approx(value), (column, property_name)

    def test_preserves_correlations(self):
        for scaler in ["RobustScaler", "MaxAbsScaler"]:
            self._walk_scaler(scaler)
            scaled = self.fit_property("X", "spearman", "x1")
            unscaled = self.checker.state.property_resolver.get_property(
                node=self._eval_input(), property="spearman", column_name="x1"
            )
            assert scaled == unscaled

    def _eval_input(self) -> nodes.NodeNG:
        call = self.checker.state.data_tracer.resolve_to_assigned_value_node(_FIT_ARGUMENTS["X"])
        kwargs = self.checker.state.node_kwarg_resolver.get(call)
        eval_input = kwargs.get("X")
        return eval_input

    @staticmethod
    def _statistics(series: pandas.Series) -> dict[str, float]:
        statistics = dict(
            mean=series.mean(),
            median=series.median(),
            q25=series.quantile(0.25),
            q75=series.quantile(0.75),
            std=series.std(),
            variance=series.var(),
            min=series.min(),
            max=series.max(),
        )
        return statistics


class TestRandomOverSamplerGuarantee(_FitArgumentTestCase):
    def _walk_sampler(self, strategy: str) -> None:
        source = _script(
            f"""
            X = data[["x1", "x2", "x97"]]
            y = labels["y"]
            sampler = imblearn.over_sampling.RandomOverSampler(sampling_strategy={strategy})
            X, y = sampler.fit_resample(X, y)
            """,
            data="numeric_uniform_dataset",
            labels="imbalanced_binary_labels",
        )
        self.walk_script(source)

    def test_calculates_resampled_counts(self):
        labels = _load("imbalanced_binary_labels")["y"]
        features = _load("numeric_uniform_dataset")[["x1", "x2", "x97"]]
        strategies = [
            ('"auto"', "auto"),
            ('"minority"', "minority"),
            ("0.55", 0.55),
            ("{0: 9000, 1: 4000}", {0: 9000, 1: 4000}),
        ]
        for strategy_source, strategy in strategies:
            self._walk_sampler(strategy_source)
            sampler = imblearn.over_sampling.RandomOverSampler(sampling_strategy=strategy, random_state=0)
            _, resampled_labels = sampler.fit_resample(features, labels)
            expected_counts = resampled_labels.value_counts()
            assert self.fit_property("X", "row_count") == len(resampled_labels), strategy
            assert self.fit_property("X", "shape") == (len(resampled_labels), 3), strategy
            assert self.fit_property("y", "row_count") == len(resampled_labels), strategy
            value_counts = self.fit_property("y", "value_counts", "y")
            assert dict(zip(value_counts.index.values, value_counts.values)) == expected_counts.to_dict(), strategy
            assert self.fit_property("y", "nunique", "y") == 2, strategy

    def test_rejects_unknown_feature_statistics(self):
        self._walk_sampler('"auto"')
        for property_name in ["mean", "value_counts", "spearman"]:
            with pytest.raises(GuaranteeSelectionError):
                self.fit_property("X", property_name, "x1")


class TestConcatenationGuarantees(_FitArgumentTestCase):
    def _walk_concatenation(self, concatenation: str) -> None:
        body = dedent("""
            X1 = data[["x1", "x2"]]
            X2 = data[["x2", "x3"]]
            X3 = data[["x4", "x5"]]
            X4 = data[["x6"]]
            y = labels["y"]
            """)
        source = _script(
            body + concatenation + "\n",
            data="numeric_uniform_dataset",
            labels="binary_labels",
        )
        self.walk_script(source)

    def test_calculates_pandas_concat_structure(self):
        frames = [pandas.DataFrame(columns=["x1", "x2"]), pandas.DataFrame(columns=["x2", "x3"])]
        cases = [
            ("axis=0", dict(axis=0)),
            ('axis="index", join="inner"', dict(axis="index", join="inner")),
            ("sort=True", dict(sort=True)),
        ]
        for arguments, keyword_arguments in cases:
            self._walk_concatenation(f"X = pandas.concat([X1, X2], {arguments})")
            expected = pandas.concat(frames, **keyword_arguments)
            assert self.fit_property("X", "columns") == list(expected.columns), arguments
            assert self.fit_property("X", "row_count") == 20000, arguments
            assert self.fit_property("X", "shape") == (20000, len(expected.columns)), arguments

    def test_calculates_columns_but_rejects_row_count_of_columnwise_pandas_concat(self):
        self._walk_concatenation('X = pandas.concat([X1, X3], axis="columns")')
        assert self.fit_property("X", "columns") == ["x1", "x2", "x4", "x5"]
        assert self.fit_property("X", "column_count") == 4
        with pytest.raises(GuaranteeSelectionError):
            self.fit_property("X", "row_count")

    def test_rejects_columns_of_columnwise_pandas_concat_with_duplicate_labels(self):
        self._walk_concatenation('X = pandas.concat([X1, X2], axis="columns")')
        with pytest.raises(NotImplementedError):
            self.fit_property("X", "columns")

    def test_calculates_numpy_concatenation_shapes(self):
        cases = {
            "numpy.concatenate([A1, A2])": (20000, 2),
            "numpy.concatenate([A1, A2], axis=1)": (10000, 4),
            "numpy.concatenate([A1, A2], axis=None)": (40000,),
            "numpy.vstack([A1, A2])": (20000, 2),
            "numpy.hstack([A1, A2])": (10000, 4),
        }
        for concatenation, expected_shape in cases.items():
            self._walk_concatenation(f"A1 = numpy.array(X1)\nA2 = numpy.array(X2)\nX = {concatenation}")
            assert self.fit_property("X", "shape") == expected_shape, concatenation
            assert self.fit_property("X", "row_count") == expected_shape[0], concatenation

    def test_rejects_numpy_concatenation_with_mismatched_shapes(self):
        self._walk_concatenation("A1 = numpy.array(X1)\nA4 = numpy.array(X4)\nX = numpy.concatenate([A1, A4])")
        with pytest.raises(ValueError):
            self.fit_property("X", "shape")


class TestFillnaGuarantees(_FitArgumentTestCase):
    def _walk_fillna(self, columns: list[str], arguments: str) -> None:
        source = _script(
            f"""
            X = data[{columns!r}]
            y = labels["y"]
            X = X.fillna({arguments})
            """,
            data="numeric_dataset_with_missing_values",
            labels="binary_labels",
        )
        self.walk_script(source)

    def test_calculates_filled_moments(self):
        self._walk_fillna(["x1", "x2"], "100.0")
        filled = _load("numeric_dataset_with_missing_values")["x1"].fillna(100.0)
        assert self.fit_property("X", "mean", "x1") == pytest.approx(filled.mean())
        assert self.fit_property("X", "variance", "x1") == pytest.approx(filled.var())
        assert self.fit_property("X", "std", "x1") == pytest.approx(filled.std())

    def test_rejects_moments_with_fill_limit(self):
        self._walk_fillna(["x1", "x2"], "100.0, limit=1")
        with pytest.raises(NotImplementedError):
            self.fit_property("X", "mean", "x1")

    def test_rejects_correlation_when_another_column_is_filled(self):
        self._walk_fillna(["x1", "x2"], "100.0")
        with pytest.raises(NotImplementedError):
            self.fit_property("X", "spearman", "x2")

    def test_preserves_correlation_without_missing_values(self):
        self._walk_fillna(["x2", "x3"], "100.0")
        expected = _load("numeric_dataset_with_missing_values")
        correlation = self.fit_property("X", "spearman", "x2")
        assert correlation["x3"] == pytest.approx(expected["x2"].corr(expected["x3"], method="spearman"))
