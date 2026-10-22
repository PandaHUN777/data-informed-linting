from textwrap import dedent

from astroid import nodes

from tests.util.ast_node_finder import find_node, string_match
from tests.util.checker_test_case_with_args import DilleCheckerTestCase
from tests.util.regex_message_test import RegexMessageTest, assert_adds_messages, assert_not_adds_messages_with_pattern

MISSING_VALIDATION_ID = "RFC-0207"


class TestMissingValidation(DilleCheckerTestCase):
    RUN_SAFE = False
    TARGET_RULES = [MISSING_VALIDATION_ID]

    def test_predicting_on_training_data_is_reported(self) -> None:
        source = dedent("""
            import sklearn.ensemble

            X = dataset
            model = sklearn.ensemble.RandomForestClassifier()
            model.fit(X, y)
            model.predict(X)
            """)
        ast = self.walk_script(source)
        prediction: nodes.Expr = find_node(ast.body, string_match("model.predict"))
        expected = RegexMessageTest.from_node(f"{MISSING_VALIDATION_ID}-.*", prediction.value)

        assert_adds_messages(self, expected)

    def test_predicting_on_distinct_validation_data_is_allowed(self) -> None:
        source = dedent("""
            import sklearn.ensemble

            X_train = training_data
            X_validation = validation_data
            model = sklearn.ensemble.RandomForestClassifier()
            model.fit(X_train, y_train)
            model.predict(X_validation)
            """)
        self.walk_script(source)

        assert_not_adds_messages_with_pattern(self, MISSING_VALIDATION_ID)

    def test_predicting_on_alias_of_training_data_is_reported(self) -> None:
        source = dedent("""
            import sklearn.ensemble

            X = dataset
            training_data = X
            model = sklearn.ensemble.RandomForestClassifier()
            model.fit(training_data, y)
            model.predict(X)
            """)
        ast = self.walk_script(source)
        prediction: nodes.Expr = find_node(ast.body, string_match("model.predict"))
        expected = RegexMessageTest.from_node(f"{MISSING_VALIDATION_ID}-.*", prediction.value)

        assert_adds_messages(self, expected)

    def test_predicting_on_train_test_split_validation_data_is_allowed(self) -> None:
        source = dedent("""
            import sklearn.ensemble
            from sklearn.model_selection import train_test_split

            X = dataset
            y = labels
            X_train, X_validation, y_train, y_validation = train_test_split(X, y)
            model = sklearn.ensemble.RandomForestClassifier()
            model.fit(X_train, y_train)
            model.predict(X_validation)
            """)
        self.walk_script(source)

        assert_not_adds_messages_with_pattern(self, MISSING_VALIDATION_ID)

    def test_manual_kfold_fold_predictions_are_allowed_without_external_validation_data(self) -> None:
        source = dedent("""
            import sklearn.ensemble
            import sklearn.model_selection

            X = dataset
            y = labels
            model = sklearn.ensemble.RandomForestClassifier()
            splitter = sklearn.model_selection.KFold(n_splits=5)
            for train_indices, test_indices in splitter.split(X):
                model.fit(X[train_indices], y[train_indices])
                model.score(X[test_indices], y[test_indices])
            """)
        self.walk_script(source)

        assert_not_adds_messages_with_pattern(self, MISSING_VALIDATION_ID)

    def test_manual_kfold_with_separate_validation_data_is_allowed(self) -> None:
        source = dedent("""
            import sklearn.ensemble
            import sklearn.model_selection

            X = dataset
            y = labels
            X_validation = validation_dataset
            y_validation = validation_labels
            model = sklearn.ensemble.RandomForestClassifier()
            splitter = sklearn.model_selection.KFold(n_splits=5)
            for train_indices, test_indices in splitter.split(X):
                model.fit(X[train_indices], y[train_indices])
                model.score(X_validation, y_validation)
            """)
        self.walk_script(source)

        assert_not_adds_messages_with_pattern(self, MISSING_VALIDATION_ID)

    def test_scaled_training_and_validation_data_are_allowed(self) -> None:
        source = dedent("""
            import sklearn.ensemble
            import sklearn.preprocessing

            X_train = training_data
            y_train = training_labels
            X_validation = validation_data
            y_validation = validation_labels
            scaler = sklearn.preprocessing.StandardScaler()
            X_train_scaled = scaler.fit_transform(X_train)
            X_validation_scaled = scaler.transform(X_validation)
            model = sklearn.ensemble.RandomForestClassifier()
            model.fit(X_train_scaled, y_train)
            model.score(X_validation_scaled, y_validation)
            """)
        self.walk_script(source)

        assert_not_adds_messages_with_pattern(self, MISSING_VALIDATION_ID)

    def test_scaled_training_and_validation_data_from_same_source_are_reported(self) -> None:
        source = dedent("""
            import sklearn.ensemble
            import sklearn.preprocessing

            X = dataset
            y = labels
            scaler = sklearn.preprocessing.StandardScaler()
            X_train_scaled = scaler.fit_transform(X)
            X_validation_scaled = scaler.transform(X)
            model = sklearn.ensemble.RandomForestClassifier()
            model.fit(X_train_scaled, y)
            model.score(X_validation_scaled, y)
            """)
        ast = self.walk_script(source)
        score: nodes.Expr = find_node(ast.body, string_match("model.score"))
        expected = RegexMessageTest.from_node(f"{MISSING_VALIDATION_ID}-.*", score.value)

        assert_adds_messages(self, expected)

    def test_scaled_training_and_unscaled_same_source_are_reported(self) -> None:
        source = dedent("""
            import sklearn.ensemble
            import sklearn.preprocessing

            X = dataset
            y = labels
            scaler = sklearn.preprocessing.StandardScaler()
            X_train_scaled = scaler.fit_transform(X)
            model = sklearn.ensemble.RandomForestClassifier()
            model.fit(X_train_scaled, y)
            X_validation = X
            model.score(X_validation, y)
            """)
        ast = self.walk_script(source)
        score: nodes.Expr = find_node(ast.body, string_match("model.score"))
        expected = RegexMessageTest.from_node(f"{MISSING_VALIDATION_ID}-.*", score.value)

        assert_adds_messages(self, expected)

    def test_scaled_training_and_distinct_validation_roots_are_allowed(self) -> None:
        source = dedent("""
            import sklearn.ensemble
            import sklearn.preprocessing

            X = dataset
            y = labels
            y_validation = validation_labels
            scaler = sklearn.preprocessing.StandardScaler()
            X_train_scaled = scaler.fit_transform(X)
            model = sklearn.ensemble.RandomForestClassifier()
            model.fit(X_train_scaled, y)
            X_validation = validation_dataset
            model.score(X_validation, y_validation)
            """)
        self.walk_script(source)

        assert_not_adds_messages_with_pattern(self, MISSING_VALIDATION_ID)

    def test_scoring_on_training_data_is_reported(self) -> None:
        source = dedent("""
            import sklearn.ensemble

            X = dataset
            model = sklearn.ensemble.RandomForestClassifier()
            model.fit(X, y)
            model.score(X, y)
            """)
        ast = self.walk_script(source)
        score: nodes.Expr = find_node(ast.body, string_match("model.score"))
        expected = RegexMessageTest.from_node(f"{MISSING_VALIDATION_ID}-.*", score.value)

        assert_adds_messages(self, expected)
