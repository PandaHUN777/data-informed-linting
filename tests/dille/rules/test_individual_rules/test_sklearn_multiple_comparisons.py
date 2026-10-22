from textwrap import dedent

from dille.rules.evaluators.structural.sklearn_performance_metrics import ALL_EVALUATION_METRIC_FUNCTIONS
from tests.util.ast_node_finder import find_k_nodes, find_node, string_match
from tests.util.checker_test_case_with_args import DilleCheckerTestCase
from tests.util.regex_message_test import RegexMessageTest, assert_adds_messages, assert_not_adds_messages_with_pattern

NO_MULTIPLE_COMPARISONS_ID = "SKM-0201"


class TestSklearnMultipleComparisons(DilleCheckerTestCase):
    RUN_SAFE = False
    TARGET_RULES = [NO_MULTIPLE_COMPARISONS_ID]

    def test_allow_one_algorithm_evaluated_on_test_data(self) -> None:
        source = dedent("""
            import sklearn.ensemble
            import sklearn.metrics

            model = sklearn.ensemble.RandomForestClassifier()
            model.fit(X_train, y_train)
            predictions = model.predict(X_test)
            sklearn.metrics.accuracy_score(y_test, predictions)
            """)
        self.walk_script(source)

        assert_not_adds_messages_with_pattern(self, f"{NO_MULTIPLE_COMPARISONS_ID}-.*")

    def test_report_cross_model_comparisons_with_same_classifier(self) -> None:
        calls = "\n".join(
            f"sklearn.metrics.{metric}(y_test, predictions_a)\n" f"sklearn.metrics.{metric}(y_test, predictions_b)"
            for metric in ALL_EVALUATION_METRIC_FUNCTIONS
        )
        source = dedent("""
            import sklearn.ensemble
            import sklearn.metrics

            model_a = sklearn.ensemble.RandomForestClassifier()
            model_a.fit(X_train, y_train)
            predictions_a = model_a.predict(X_test)
            model_b = sklearn.ensemble.RandomForestClassifier()
            model_b.fit(X_train, y_train)
            predictions_b = model_b.predict(X_test)
            """)
        source += calls
        ast = self.walk_script(source)
        expected = [
            RegexMessageTest.from_node(f"{NO_MULTIPLE_COMPARISONS_ID}-.*", call.value)
            for metric in ALL_EVALUATION_METRIC_FUNCTIONS
            for call in find_k_nodes(ast.body, 2, string_match(f"sklearn.metrics.{metric}"))
        ]
        assert_adds_messages(self, *expected)

    def test_report_cross_model_comparisons_with_same_classifier_and_variable_names(self) -> None:
        calls = "\n".join(
            f"sklearn.metrics.{metric}(y_test, predictions_a)\n" f"sklearn.metrics.{metric}(y_test, predictions_b)"
            for metric in ALL_EVALUATION_METRIC_FUNCTIONS
        )
        source = dedent("""
            import sklearn.ensemble
            import sklearn.metrics

            model = sklearn.ensemble.RandomForestClassifier()
            model.fit(X_train, y_train)
            predictions_a = model.predict(X_test)
            model = sklearn.ensemble.RandomForestClassifier()
            model.fit(X_train, y_train)
            predictions_b = model.predict(X_test)
            """)
        source += calls
        ast = self.walk_script(source)
        expected = [
            RegexMessageTest.from_node(f"{NO_MULTIPLE_COMPARISONS_ID}-.*", call.value)
            for metric in ALL_EVALUATION_METRIC_FUNCTIONS
            for call in find_k_nodes(ast.body, 2, string_match(f"sklearn.metrics.{metric}"))
        ]
        assert_adds_messages(self, *expected)

    def test_report_cross_model_comparison_with_same_classifier_and_variable_names_with_different_hyperparameters(
        self,
    ) -> None:
        calls = "\n".join(
            f"sklearn.metrics.{metric}(y_test, predictions_a)\n" f"sklearn.metrics.{metric}(y_test, predictions_b)"
            for metric in ALL_EVALUATION_METRIC_FUNCTIONS
        )
        source = dedent("""
            import sklearn.ensemble
            import sklearn.metrics

            model = sklearn.ensemble.RandomForestClassifier(n_estimators=100)
            model.fit(X_train, y_train)
            predictions_a = model.predict(X_test)
            model = sklearn.ensemble.RandomForestClassifier(n_estimators=1000)
            model.fit(X_train, y_train)
            predictions_b = model.predict(X_test)
            """)
        source += calls
        ast = self.walk_script(source)
        expected = [
            RegexMessageTest.from_node(f"{NO_MULTIPLE_COMPARISONS_ID}-.*", call.value)
            for metric in ALL_EVALUATION_METRIC_FUNCTIONS
            for call in find_k_nodes(ast.body, 2, string_match(f"sklearn.metrics.{metric}"))
        ]
        assert_adds_messages(self, *expected)

    def test_report_cross_model_comparisons_different_variable_names(self) -> None:
        source = dedent("""
            import sklearn.ensemble
            import sklearn.metrics

            model_a = sklearn.ensemble.RandomForestClassifier()
            model_a.fit(X_train, y_train)
            predictions_a = model_a.predict(X_test)
            model_b = sklearn.ensemble.RandomForestClassifier()
            model_b.fit(X_train, y_train)
            predictions_b = model_b.predict(X_test)
            sklearn.metrics.accuracy_score(y_test, predictions_a)
            sklearn.metrics.f1_score(y_test, predictions_b)
            """)
        ast = self.walk_script(source)
        expected = [
            RegexMessageTest.from_node(
                "SKM-0201-.*",
                find_node(ast.body, string_match(f"sklearn.metrics.{metric}")).value,
            )
            for metric in ("accuracy_score", "f1_score")
        ]
        assert_adds_messages(self, *expected)

    def test_allow_two_model_evaluations_with_different_test_data(self) -> None:
        source = dedent("""
            import sklearn.ensemble
            import sklearn.metrics

            model_a = sklearn.ensemble.RandomForestClassifier()
            model_a.fit(X_train, y_train)
            predictions_a = model_a.predict(X_test_a)
            model_b = sklearn.ensemble.RandomForestClassifier()
            model_b.fit(X_train, y_train)
            predictions_b = model_b.predict(X_test_b)
            sklearn.metrics.accuracy_score(y_test_a, predictions_a)
            sklearn.metrics.accuracy_score(y_test_b, predictions_b)
            """)
        self.walk_script(source)

        assert_not_adds_messages_with_pattern(self, f"{NO_MULTIPLE_COMPARISONS_ID}-.*")

    def test_report_cross_model_evaluations_with_different_preprocessing_types(self) -> None:
        source = dedent("""
            import sklearn.ensemble
            import sklearn.metrics
            import sklearn.preprocessing

            scaler = sklearn.preprocessing.StandardScaler()
            imputer = sklearn.preprocessing.SimpleImputer()
            model_a = sklearn.ensemble.RandomForestClassifier()
            model_a.fit(scaler.fit_transform(X_train), y_train)
            predictions_a = model_a.predict(scaler.transform(X_test))
            model_b = sklearn.ensemble.RandomForestClassifier()
            model_b.fit(imputer.fit_transform(X_train), y_train)
            predictions_b = model_b.predict(imputer.transform(X_test))
            sklearn.metrics.accuracy_score(y_test, predictions_a)
            sklearn.metrics.accuracy_score(y_test, predictions_b)
            """)
        ast = self.walk_script(source)
        expected = [
            RegexMessageTest.from_node(f"{NO_MULTIPLE_COMPARISONS_ID}-.*", call.value)
            for call in find_k_nodes(ast.body, 2, string_match("sklearn.metrics.accuracy_score"))
        ]
        assert_adds_messages(self, *expected)

    def test_report_cross_model_evaluation_with_different_preprocessing_step_counts(self) -> None:
        source = dedent("""
            import sklearn.ensemble
            import sklearn.metrics
            import sklearn.preprocessing

            scaler = sklearn.preprocessing.StandardScaler()
            imputer = sklearn.preprocessing.SimpleImputer()
            model_a = sklearn.ensemble.RandomForestClassifier()
            model_a.fit(scaler.fit_transform(imputer.fit_transform(X_train)), y_train)
            predictions_a = model_a.predict(scaler.transform(imputer.transform(X_test)))
            model_b = sklearn.ensemble.RandomForestClassifier()
            model_b.fit(imputer.fit_transform(X_train), y_train)
            predictions_b = model_b.predict(imputer.transform(X_test))
            sklearn.metrics.accuracy_score(y_test, predictions_a)
            sklearn.metrics.accuracy_score(y_test, predictions_b)
            """)
        ast = self.walk_script(source)
        expected = [
            RegexMessageTest.from_node(f"{NO_MULTIPLE_COMPARISONS_ID}-.*", call.value)
            for call in find_k_nodes(ast.body, 2, string_match("sklearn.metrics.accuracy_score"))
        ]
        assert_adds_messages(self, *expected)

    def test_allow_cross_model_evaluations_with_different_sources(self) -> None:
        source = dedent("""
            import sklearn.ensemble
            import sklearn.metrics
            import sklearn.preprocessing

            test_a = pandas.read_csv("test_a.csv")
            test_b = pandas.read_csv("test_b.csv")
            scaler_a = sklearn.preprocessing.StandardScaler()
            scaler_b = sklearn.preprocessing.StandardScaler()
            model_a = sklearn.ensemble.RandomForestClassifier()
            model_a.fit(X_train, y_train)
            predictions_a = model_a.predict(scaler_a.fit_transform(test_a))
            model_b = sklearn.ensemble.RandomForestClassifier()
            model_b.fit(X_train, y_train)
            predictions_b = model_b.predict(scaler_b.fit_transform(test_b))
            sklearn.metrics.accuracy_score(y_test_a, predictions_a)
            sklearn.metrics.accuracy_score(y_test_b, predictions_b)
            """)
        self.walk_script(source)

        assert_not_adds_messages_with_pattern(self, f"{NO_MULTIPLE_COMPARISONS_ID}-.*")

    def test_allow_evaluate_one_algorithm_with_multiple_metrics(self) -> None:
        calls = "\n".join(f"sklearn.metrics.{metric}(y_test, predictions)" for metric in ALL_EVALUATION_METRIC_FUNCTIONS)
        source = dedent("""
            import sklearn.ensemble
            import sklearn.metrics

            model = sklearn.ensemble.RandomForestClassifier()
            model.fit(X_train, y_train)
            predictions = model.predict(X_test)
            """)
        source += calls
        self.walk_script(source)

        assert_not_adds_messages_with_pattern(self, f"{NO_MULTIPLE_COMPARISONS_ID}-.*")

    def test_allow_manual_kfold_evaluations_of_one_algorithm(self) -> None:
        source = dedent("""
            import sklearn.ensemble
            import sklearn.metrics
            import sklearn.model_selection

            model = sklearn.ensemble.RandomForestClassifier()
            splitter = sklearn.model_selection.KFold(n_splits=2)
            for train_indices, test_indices in splitter.split(X):
                model.fit(X[train_indices], y[train_indices])
                predictions = model.predict(X[test_indices])
                sklearn.metrics.accuracy_score(y[test_indices], predictions)
            """)
        self.walk_script(source)

        assert_not_adds_messages_with_pattern(self, f"{NO_MULTIPLE_COMPARISONS_ID}-.*")
