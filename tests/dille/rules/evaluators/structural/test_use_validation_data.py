from textwrap import dedent

from astroid import nodes

from tests.util.ast_node_finder import find_node, string_match
from tests.util.checker_test_case_with_args import DilleCheckerTestCase
from tests.util.regex_message_test import RegexMessageTest, assert_adds_messages, assert_not_adds_messages_with_pattern

_USE_VALIDATION_DATA_ID = "RFC-0207"
_USE_VALIDATION_DATA_ID_PATTERN = f'{_USE_VALIDATION_DATA_ID}-.*'


class TestUseValidationData(DilleCheckerTestCase):
    RUN_SAFE = False
    TARGET_RULES = [_USE_VALIDATION_DATA_ID]

    def test_allows_evaluation_on_train_test_split_data_loaded_from_csv(self) -> None:
        source = dedent("""
            import pandas
            import sklearn.ensemble
            import sklearn.model_selection

            X = pandas.read_csv("features.csv")
            y = pandas.read_csv("labels.csv")
            X_train, X_test, y_train, y_test = sklearn.model_selection.train_test_split(X, y)
            model = sklearn.ensemble.RandomForestClassifier()
            model.fit(X_train, y_train)
            predictions = model.predict(X_test)
            """)
        self.walk_script(source)

        assert_not_adds_messages_with_pattern(self, _USE_VALIDATION_DATA_ID)

    def test_reports_evaluation_without_predicting_on_test_data(self) -> None:
        source = dedent("""
            import pandas
            import sklearn.ensemble
            import sklearn.model_selection

            X = pandas.read_csv("features.csv")
            y = pandas.read_csv("labels.csv")
            X_train, X_test, y_train, y_test = sklearn.model_selection.train_test_split(X, y)
            model = sklearn.ensemble.RandomForestClassifier()
            model.fit(X_train, y_train)
            predictions = model.predict(X_train)
            """)
        ast = self.walk_script(source)
        prediction: nodes.Assign = find_node(ast.body, string_match("model.predict"))
        expected = RegexMessageTest.from_node(_USE_VALIDATION_DATA_ID_PATTERN, prediction.value)

        assert_adds_messages(self, expected)

    def test_allows_evaluation_with_k_fold_cross_validation(self) -> None:
        source = dedent("""
            import pandas
            import sklearn.ensemble
            import sklearn.model_selection

            X = pandas.read_csv("features.csv")
            y = pandas.read_csv("labels.csv")
            model = sklearn.ensemble.RandomForestClassifier()
            splitter = sklearn.model_selection.KFold(n_splits=5)
            for train_indices, test_indices in splitter.split(X):
                model.fit(X[train_indices], y[train_indices])
                predictions = model.predict(X[test_indices])
            """)
        self.walk_script(source)

        assert_not_adds_messages_with_pattern(self, _USE_VALIDATION_DATA_ID)
