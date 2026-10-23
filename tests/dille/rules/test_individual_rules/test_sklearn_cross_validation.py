from textwrap import dedent

from astroid import nodes

from tests.util.ast_node_finder import find_node, string_match
from tests.util.checker_test_case_with_args import DilleCheckerTestCase
from tests.util.regex_message_test import RegexMessageTest, assert_adds_messages, assert_not_adds_messages_with_pattern

CV_SPLITTERS = [
    "BaseShuffleSplit",
    "KFold",
    "ShuffleSplit",
    "StratifiedKFold",
    "StratifiedShuffleSplit",
    "GroupKFold",
    "GroupShuffleSplit",
    "LeaveOneOut",
    "LeavePOut",
    "LeaveOneGroupOut",
    "LeavePGroupsOut",
    "TimeSeriesSplit",
]

CV_EVALUATORS = [
    "cross_val_score",
    "cross_validate",
    "cross_val_predict",
    "learning_curve",
    "validation_curve",
    "permutation_test_score",
]

MISSING_CV_ID = "RFC-0201"


class TestSklearnCrossValidation(DilleCheckerTestCase):
    RUN_SAFE = False
    TARGET_RULES = [MISSING_CV_ID]

    def test_fit_without_cross_validation_is_reported(self) -> None:
        source = dedent("""
            import sklearn.ensemble

            model = sklearn.ensemble.RandomForestClassifier()
            model.fit(X, y)
            """)
        ast = self.walk_script(source)
        fit_call = find_node(ast.body, string_match("model.fit"))

        expected = RegexMessageTest.from_node(MISSING_CV_ID, fit_call.value)
        assert_adds_messages(self, expected)

    def test_cross_validation_evaluator_for_same_estimator_is_allowed(self) -> None:
        evaluator_calls = "\n".join(f"sklearn.model_selection.{name}(model, X, y)" for name in CV_EVALUATORS)
        source = dedent("""
            import sklearn.ensemble
            import sklearn.model_selection

            model = sklearn.ensemble.RandomForestClassifier()
            """)
        source += evaluator_calls + "\n"
        source += "model.fit(X, y)"
        self.walk_script(source)

        assert_not_adds_messages_with_pattern(self, MISSING_CV_ID)

    def test_supported_splitters_passed_to_cross_validation_are_allowed(self) -> None:
        evaluator_calls = "\n".join(
            f"sklearn.model_selection.cross_val_score(model, X, y, cv=sklearn.model_selection.{splitter}())"
            for splitter in CV_SPLITTERS
        )
        source = dedent("""
            import sklearn.ensemble
            import sklearn.model_selection

            model = sklearn.ensemble.RandomForestClassifier()
            """)
        source += evaluator_calls + "\n"
        source += "model.fit(X, y)"
        self.walk_script(source)

        assert_not_adds_messages_with_pattern(self, MISSING_CV_ID)

    def test_manual_kfold_iteration_with_fit_in_loop_is_allowed(self) -> None:
        source = dedent("""
            import sklearn.ensemble
            import sklearn.model_selection

            model = sklearn.ensemble.RandomForestClassifier()
            splitter = sklearn.model_selection.KFold(n_splits=5)
            for train_indices, test_indices in splitter.split(X):
                model.fit(X[train_indices], y[train_indices])
            """)
        self.walk_script(source)

        assert_not_adds_messages_with_pattern(self, MISSING_CV_ID)

    def test_manual_kfold_iteration_over_named_iterator_is_allowed(self) -> None:
        source = dedent("""
            import sklearn.ensemble
            import sklearn.model_selection

            model = sklearn.ensemble.RandomForestClassifier()
            splitter = sklearn.model_selection.KFold(n_splits=5)
            folds = splitter.split(X)
            for train_indices, test_indices in folds:
                model.fit(X[train_indices], y[train_indices])
            """)
        self.walk_script(source)

        assert_not_adds_messages_with_pattern(self, MISSING_CV_ID)

    def test_unconsumed_manual_kfold_splits_do_not_count_as_cross_validation(self) -> None:
        source = dedent("""
            import sklearn.ensemble
            import sklearn.model_selection

            model = sklearn.ensemble.RandomForestClassifier()
            splitter = sklearn.model_selection.KFold(n_splits=5)
            splits = splitter.split(X)
            model.fit(X, y)
            """)
        ast = self.walk_script(source)
        fit_call = find_node(ast.body, string_match("model.fit"))

        expected = RegexMessageTest.from_node(MISSING_CV_ID, fit_call.value)
        assert_adds_messages(self, expected)

    def test_grid_search_with_splitter_for_same_estimator_is_allowed(self) -> None:
        source = dedent("""
            import sklearn.ensemble
            from sklearn.experimental import enable_halving_search_cv
            import sklearn.model_selection

            model = sklearn.ensemble.RandomForestClassifier()
            search = sklearn.model_selection.GridSearchCV(
                model, {"n_estimators": [10]}, cv=sklearn.model_selection.StratifiedKFold()
            )
            search.fit(X, y)
            random_search = sklearn.model_selection.RandomizedSearchCV(
                model, {"n_estimators": [10]}, n_iter=1, cv=sklearn.model_selection.ShuffleSplit()
            )
            random_search.fit(X, y)
            halving_search = sklearn.model_selection.HalvingGridSearchCV(model, {"n_estimators": [10]})
            halving_search.fit(X, y)
            halving_random_search = sklearn.model_selection.HalvingRandomSearchCV(
                model, {"n_estimators": [10]}, n_candidates=1
            )
            halving_random_search.fit(X, y)
            model.fit(X, y)
            """)
        self.walk_script(source)

        assert_not_adds_messages_with_pattern(self, MISSING_CV_ID)

    def test_unfitted_grid_search_does_not_count_as_cross_validation(self) -> None:
        source = dedent("""
            import sklearn.ensemble
            import sklearn.model_selection

            model = sklearn.ensemble.RandomForestClassifier()
            search = sklearn.model_selection.GridSearchCV(model, {"n_estimators": [10]})
            model.fit(X, y)
            """)
        ast = self.walk_script(source)
        fit_call = find_node(ast.body, string_match("model.fit"))

        expected = RegexMessageTest.from_node(MISSING_CV_ID, fit_call.value)
        assert_adds_messages(self, expected)

    def test_unused_splitter_does_not_count_as_cross_validation(self) -> None:
        source = dedent("""
            import sklearn.ensemble
            import sklearn.model_selection

            model = sklearn.ensemble.RandomForestClassifier()
            cv = sklearn.model_selection.KFold()
            model.fit(X, y)
            """)
        ast = self.walk_script(source)
        fit_call = find_node(ast.body, string_match("model.fit"))

        expected = RegexMessageTest.from_node(MISSING_CV_ID, fit_call.value)
        assert_adds_messages(self, expected)

    def test_cross_validation_for_another_estimator_does_not_count(self) -> None:
        source = dedent("""
            import sklearn.ensemble
            import sklearn.model_selection

            model = sklearn.ensemble.RandomForestClassifier()
            other_model = sklearn.ensemble.RandomForestClassifier()
            sklearn.model_selection.cross_val_score(other_model, X, y)
            model.fit(X, y)
            """)
        ast = self.walk_script(source)
        fit_call: nodes.Expr = find_node(ast.body, string_match("model.fit"))

        expected = RegexMessageTest.from_node(MISSING_CV_ID, fit_call.value)
        assert_adds_messages(self, expected)
