from textwrap import dedent

from dille.rules.evaluators.sklearn_endpoint_sets import (
    ALL_EVALUATION_METRIC_FUNCTIONS,
    CLASSIFICATION_METRIC_FUNCTIONS,
    CLASSIFICATION_SCORING_FUNCTIONS,
    REGRESSION_METRIC_FUNCTIONS,
    REGRESSION_SCORING_FUNCTIONS,
)
from tests.util.ast_node_finder import find_k_nodes, find_node, string_match
from tests.util.checker_test_case_with_args import DilleCheckerTestCase
from tests.util.regex_message_test import (
    RegexMessageTest,
    assert_adds_messages,
    assert_adds_messages_strict,
    assert_not_adds_any_messages,
    assert_not_adds_messages_with_pattern,
)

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


RFC_INVALID_METRICS = "RFC-0206"
DTR_INVALID_METRICS = "DTR-0201"

RFC_INVALID_SCORE = "RFC-0208"
DTR_INVALID_SCORE = "DTR-0202"


# TODO: Split this test module into two: one for scoring metrics and one for evaluation metrics.
class TestEvaluationMetricsAndScoringMetrics(DilleCheckerTestCase):
    RUN_SAFE = False
    TARGET_RULES = [RFC_INVALID_METRICS, RFC_INVALID_SCORE, DTR_INVALID_METRICS, DTR_INVALID_SCORE]

    def test_report_regression_metrics_on_classifier_predictions(self) -> None:
        calls = "\n".join(f"sklearn.metrics.{metric}(y, predictions)" for metric in REGRESSION_METRIC_FUNCTIONS)
        source = dedent("""
            import sklearn.ensemble
            import sklearn.metrics

            model = sklearn.ensemble.RandomForestClassifier()
            model.fit(X_train, y_train)
            predictions = model.predict(X)
            """)
        source += calls
        ast = self.walk_script(source)
        expected = [
            RegexMessageTest.from_node(
                f"{RFC_INVALID_METRICS}-{_METRIC_ENDING[metric]}",
                find_node(ast.body, string_match(f"sklearn.metrics.{metric}")).value,
            )
            for metric in REGRESSION_METRIC_FUNCTIONS
        ]
        assert_adds_messages(self, *expected)

    def test_allow_classification_metrics_on_classifier_predictions(self) -> None:
        calls = "\n".join(f"sklearn.metrics.{metric}(y, predictions)" for metric in CLASSIFICATION_METRIC_FUNCTIONS)
        source = dedent("""
            import sklearn.ensemble
            import sklearn.metrics

            model = sklearn.ensemble.RandomForestClassifier()
            model.fit(X_train, y_train)
            predictions = model.predict(X)
            """)
        source += calls
        self.walk_script(source)
        assert_not_adds_messages_with_pattern(self, RFC_INVALID_METRICS)

    def test_report_classification_metrics_on_regressor_predictions(self) -> None:
        calls = "\n".join(f"sklearn.metrics.{metric}(y, predictions)" for metric in CLASSIFICATION_METRIC_FUNCTIONS)
        source = dedent("""
            import sklearn.metrics
            import sklearn.tree

            model = sklearn.tree.DecisionTreeRegressor()
            model.fit(X_train, y_train)
            predictions = model.predict(X)
            """)
        source += calls
        ast = self.walk_script(source)
        expected = [
            RegexMessageTest.from_node(
                f"{DTR_INVALID_METRICS}-{_METRIC_ENDING[metric]}",
                find_node(ast.body, string_match(f"sklearn.metrics.{metric}")).value,
            )
            for metric in CLASSIFICATION_METRIC_FUNCTIONS
        ]
        assert_adds_messages(self, *expected)

    def test_allow_regression_metrics_on_regressor_predictions(self) -> None:
        calls = "\n".join(f"sklearn.metrics.{metric}(y, predictions)" for metric in REGRESSION_METRIC_FUNCTIONS)
        source = dedent("""
            import sklearn.metrics
            import sklearn.tree

            model = sklearn.tree.DecisionTreeRegressor()
            model.fit(X_train, y_train)
            predictions = model.predict(X)
            """)
        source += calls
        self.walk_script(source)
        assert_not_adds_messages_with_pattern(self, DTR_INVALID_METRICS)

    def test_report_regression_scoring_function_on_classifier_predictions(self) -> None:
        calls = "\n".join(
            f"{MODEL_SELECTION_ENDPOINTS[endpoint].format(scoring=score_method)}\n"
            for endpoint in MODEL_SELECTION_ENDPOINTS
            for score_method in REGRESSION_SCORING_FUNCTIONS
        )
        source = dedent("""
            import sklearn.ensemble
            import sklearn.model_selection

            model = sklearn.ensemble.RandomForestClassifier()
            """)
        source += calls
        ast = self.walk_script(source)
        expected = list()
        for index, endpoint in enumerate(MODEL_SELECTION_ENDPOINTS, start=1):
            endpoint_nodes = find_k_nodes(
                ast.body,
                len(REGRESSION_SCORING_FUNCTIONS),
                string_match(f"{endpoint}(model"),
            )
            expected.extend(
                RegexMessageTest.from_node(f"{RFC_INVALID_SCORE}-{index}", endpoint_node.value)
                for endpoint_node in endpoint_nodes
            )
        assert_adds_messages_strict(self, *expected)

    def test_allow_classification_scoring_function_on_classifier_predictions(self) -> None:
        calls = "\n".join(
            f"{MODEL_SELECTION_ENDPOINTS[endpoint].format(scoring=score_method)}\n"
            for endpoint in MODEL_SELECTION_ENDPOINTS
            for score_method in CLASSIFICATION_SCORING_FUNCTIONS
        )
        source = dedent("""
            import sklearn.ensemble
            import sklearn.model_selection

            model = sklearn.ensemble.RandomForestClassifier()
            """)
        source += calls
        self.walk_script(source)
        assert_not_adds_messages_with_pattern(self, RFC_INVALID_SCORE)

    def test_report_classification_scoring_function_on_regression_predictions(self) -> None:
        calls = "\n".join(
            f"{MODEL_SELECTION_ENDPOINTS[endpoint].format(scoring=score_method)}\n"
            for endpoint in MODEL_SELECTION_ENDPOINTS
            for score_method in CLASSIFICATION_SCORING_FUNCTIONS
        )
        source = dedent("""
            import sklearn.tree
            import sklearn.model_selection

            model = sklearn.tree.DecisionTreeRegressor()
            """)
        source += calls
        ast = self.walk_script(source)
        expected = list()
        for index, endpoint in enumerate(MODEL_SELECTION_ENDPOINTS, start=1):
            endpoint_nodes = find_k_nodes(
                ast.body,
                len(CLASSIFICATION_SCORING_FUNCTIONS),
                string_match(f"{endpoint}(model"),
            )
            expected.extend(
                RegexMessageTest.from_node(f"{DTR_INVALID_SCORE}-{index}", endpoint_node.value)
                for endpoint_node in endpoint_nodes
            )
        assert_adds_messages_strict(self, *expected)

    def test_allow_regression_scoring_function_on_regression_predictions(self) -> None:
        calls = "\n".join(
            f"{MODEL_SELECTION_ENDPOINTS[endpoint].format(scoring=score_method)}\n"
            for endpoint in MODEL_SELECTION_ENDPOINTS
            for score_method in REGRESSION_SCORING_FUNCTIONS
        )
        source = dedent("""
            import sklearn.ensemble
            import sklearn.model_selection

            model = sklearn.tree.DecisionTreeRegressor()
            """)
        source += calls
        self.walk_script(source)
        assert_not_adds_messages_with_pattern(self, DTR_INVALID_SCORE)

    def test_allow_unrelated_regression_metric(self) -> None:
        calls = "\n".join(f"sklearn.metrics.{metric}(y_other, unrelated_predictions)" for metric in REGRESSION_METRIC_FUNCTIONS)
        source = dedent("""
            import sklearn.metrics
            import sklearn.tree

            model = sklearn.tree.DecisionTreeRegressor()
            model.fit(X_train, y_train)
            """)
        source += calls
        self.walk_script(source)
        assert_not_adds_any_messages(self)

    def test_allow_unrelated_invalid_scoring_function(self) -> None:
        calls = "\n".join(
            f"{MODEL_SELECTION_ENDPOINTS[endpoint].format(scoring=score_method)}\n"
            for endpoint in MODEL_SELECTION_ENDPOINTS
            for score_method in CLASSIFICATION_SCORING_FUNCTIONS
        )
        source = dedent("""
            import sklearn.model_selection

            model = unrelated_model
            """)
        source += calls
        self.walk_script(source)
        assert_not_adds_any_messages(self)
