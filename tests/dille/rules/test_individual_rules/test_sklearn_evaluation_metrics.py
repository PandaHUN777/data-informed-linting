from dille.rules.evaluators.structural.evaluation_metrics import (
    ALL_EVALUATION_METRIC_FUNCTIONS,
    CLASSIFICATION_METRIC_FUNCTIONS,
    REGRESSION_METRIC_FUNCTIONS,
)
from tests.util.ast_node_finder import find_node, string_match
from tests.util.checker_test_case_with_args import DilleCheckerTestCase
from tests.util.regex_message_test import RegexMessageTest, assert_adds_messages, assert_not_adds_messages_with_pattern

MODEL_SELECTION_ENDPOINTS = dict(
    cross_val_score="sklearn.model_selection.cross_val_score(model, X, y, scoring={scoring!r})",
    cross_validate="sklearn.model_selection.cross_validate(model, X, y, scoring={scoring!r})",
    GridSearchCV="sklearn.model_selection.GridSearchCV(model, {{}}, scoring={scoring!r})",
    RandomizedSearchCV="sklearn.model_selection.RandomizedSearchCV(model, {{}}, scoring={scoring!r})",
    learning_curve="sklearn.model_selection.learning_curve(model, X, y, scoring={scoring!r})",
    permutation_test_score="sklearn.model_selection.permutation_test_score(model, X, y, scoring={scoring!r})",
    validation_curve=(
        "sklearn.model_selection.validation_curve(model, X, y, "
        "param_name='max_depth', param_range=[1, 2], scoring={scoring!r})"
    ),
)

_METRIC_ENDING = dict((metric, index) for index, metric in enumerate(ALL_EVALUATION_METRIC_FUNCTIONS, start=1))


class TestSklearnEvaluationMetrics(DilleCheckerTestCase):
    RUN_SAFE = False
    TARGET_RULES = ["RFC-0206", "RFC-0208", "DTR-0201", "DTR-0202"]

    def test_all_regression_metrics_on_classifier_predictions_are_reported(self) -> None:
        calls = "\n".join(f"sklearn.metrics.{metric}(y, predictions)" for metric in REGRESSION_METRIC_FUNCTIONS)
        source = f"""
import sklearn.ensemble
import sklearn.metrics

model = sklearn.ensemble.RandomForestClassifier()
predictions = model.predict(X)
{calls}
"""
        ast = self.walk_script(source)
        expected = [
            RegexMessageTest.from_node(
                f"RFC-0206-{_METRIC_ENDING[metric]}",
                find_node(ast.body, string_match(f"sklearn.metrics.{metric}")).value,
            )
            for metric in REGRESSION_METRIC_FUNCTIONS
        ]
        assert_adds_messages(self, *expected)

    def test_all_classification_metrics_on_classifier_predictions_are_allowed(self) -> None:
        calls = "\n".join(
            f"sklearn.metrics.{metric}(y, predictions)" for metric in CLASSIFICATION_METRIC_FUNCTIONS
        )
        source = f"""
import sklearn.ensemble
import sklearn.metrics

model = sklearn.ensemble.RandomForestClassifier()
predictions = model.predict(X)
{calls}
"""
        self.walk_script(source)
        assert_not_adds_messages_with_pattern(self, "RFC-0206")

    def test_all_classification_metrics_on_regressor_predictions_are_reported(self) -> None:
        calls = "\n".join(
            f"sklearn.metrics.{metric}(y, predictions)" for metric in CLASSIFICATION_METRIC_FUNCTIONS
        )
        source = f"""
import sklearn.metrics
import sklearn.tree

model = sklearn.tree.DecisionTreeRegressor()
predictions = model.predict(X)
{calls}
"""
        ast = self.walk_script(source)
        expected = [
            RegexMessageTest.from_node(
                f"DTR-0201-{_METRIC_ENDING[metric]}",
                find_node(ast.body, string_match(f"sklearn.metrics.{metric}")).value,
            )
            for metric in CLASSIFICATION_METRIC_FUNCTIONS
        ]
        assert_adds_messages(self, *expected)

    def test_all_regression_metrics_on_regressor_predictions_are_allowed(self) -> None:
        calls = "\n".join(f"sklearn.metrics.{metric}(y, predictions)" for metric in REGRESSION_METRIC_FUNCTIONS)
        source = f"""
import sklearn.metrics
import sklearn.tree

model = sklearn.tree.DecisionTreeRegressor()
predictions = model.predict(X)
{calls}
"""
        self.walk_script(source)
        assert_not_adds_messages_with_pattern(self, "DTR-0201")

    def test_regression_metric_unrelated_to_registered_predictors_is_ignored(self) -> None:
        source = """
import sklearn.metrics

sklearn.metrics.r2_score(y, unrelated_predictions)
"""
        self.walk_script(source)
        assert_not_adds_messages_with_pattern(self, "RFC-0206", "DTR-0201")

    def test_all_model_selection_endpoints_check_regression_scorers_and_allow_classification(self) -> None:
        calls = "\n".join(
            f"{MODEL_SELECTION_ENDPOINTS[endpoint].format(scoring='neg_mean_squared_error')}\n"
            f"{MODEL_SELECTION_ENDPOINTS[endpoint].format(scoring='accuracy')}"
            for endpoint in MODEL_SELECTION_ENDPOINTS
        )
        source = f"""
import sklearn.ensemble
import sklearn.model_selection

model = sklearn.ensemble.RandomForestClassifier()
{calls}
"""
        ast = self.walk_script(source)
        expected = [
            RegexMessageTest.from_node(
                f"RFC-0208-{index}",
                find_node(ast.body, string_match(f"{endpoint}(model")).value,
            )
            for index, endpoint in enumerate(MODEL_SELECTION_ENDPOINTS, start=1)
        ]
        assert_adds_messages(self, *expected)

    def test_all_model_selection_endpoints_check_classification_scorers_for_regressors(self) -> None:
        calls = "\n".join(
            f"{MODEL_SELECTION_ENDPOINTS[endpoint].format(scoring='accuracy')}\n"
            f"{MODEL_SELECTION_ENDPOINTS[endpoint].format(scoring='r2')}"
            for endpoint in MODEL_SELECTION_ENDPOINTS
        )
        source = f"""
import sklearn.model_selection
import sklearn.tree

model = sklearn.tree.DecisionTreeRegressor()
{calls}
"""
        ast = self.walk_script(source)
        expected = [
            RegexMessageTest.from_node(
                f"DTR-0202-{index}",
                find_node(ast.body, string_match(f"{endpoint}(model")).value,
            )
            for index, endpoint in enumerate(MODEL_SELECTION_ENDPOINTS, start=1)
        ]
        assert_adds_messages(self, *expected)

    def test_regression_scoring_functions_are_allowed_for_regressors(self) -> None:
        calls = "\n".join(
            MODEL_SELECTION_ENDPOINTS[endpoint].format(scoring="neg_mean_squared_error")
            for endpoint in MODEL_SELECTION_ENDPOINTS
        )
        source = f"""
import sklearn.model_selection
import sklearn.tree

model = sklearn.tree.DecisionTreeRegressor()
{calls}
"""
        self.walk_script(source)
        assert_not_adds_messages_with_pattern(self, "DTR-0202")
