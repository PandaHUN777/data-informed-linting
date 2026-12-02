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
            import pandas
            import sklearn.ensemble
            X = pandas.read_csv("dataset.csv")

            y = pandas.read_csv("labels.csv")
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
            import pandas
            import sklearn.ensemble
            X_train = pandas.read_csv("training_data.csv")
            X_validation = pandas.read_csv("validation_data.csv")

            y_train = pandas.read_csv("training_labels.csv")
            model = sklearn.ensemble.RandomForestClassifier()
            model.fit(X_train, y_train)
            model.predict(X_validation)
            """)
        self.walk_script(source)

        assert_not_adds_messages_with_pattern(self, f"{MISSING_VALIDATION_ID}-.*")

    def test_predicting_on_alias_of_training_data_is_reported(self) -> None:
        source = dedent("""
            import pandas
            import sklearn.ensemble
            X = pandas.read_csv("dataset.csv")

            y = pandas.read_csv("labels.csv")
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
            import pandas
            import sklearn.ensemble
            from sklearn.model_selection import train_test_split

            X = pandas.read_csv("dataset.csv")
            y = pandas.read_csv("labels.csv")
            X_train, X_validation, y_train, y_validation = train_test_split(X, y)
            model = sklearn.ensemble.RandomForestClassifier()
            model.fit(X_train, y_train)
            model.predict(X_validation)
            """)
        self.walk_script(source)

        assert_not_adds_messages_with_pattern(self, f"{MISSING_VALIDATION_ID}-.*")

    def test_manual_kfold_fold_predictions_are_allowed_without_external_validation_data(self) -> None:
        source = dedent("""
            import numpy
            import sklearn.ensemble
            import sklearn.model_selection

            X = numpy.loadtxt("dataset.csv", delimiter=",")
            y = numpy.loadtxt("labels.csv", delimiter=",")
            model = sklearn.ensemble.RandomForestClassifier()
            splitter = sklearn.model_selection.KFold(n_splits=5)
            for train_indices, test_indices in splitter.split(X):
                model.fit(X[train_indices], y[train_indices])
                model.score(X[test_indices], y[test_indices])
            """)
        self.walk_script(source)

        assert_not_adds_messages_with_pattern(self, f"{MISSING_VALIDATION_ID}-.*")

    def test_manual_kfold_with_separate_validation_data_is_allowed(self) -> None:
        source = dedent("""
            import numpy
            import sklearn.ensemble
            import sklearn.model_selection

            X = numpy.loadtxt("dataset.csv", delimiter=",")
            y = numpy.loadtxt("labels.csv", delimiter=",")
            X_validation = numpy.loadtxt("validation_dataset.csv", delimiter=",")
            y_validation = numpy.loadtxt("validation_labels.csv", delimiter=",")
            model = sklearn.ensemble.RandomForestClassifier()
            splitter = sklearn.model_selection.KFold(n_splits=5)
            for train_indices, test_indices in splitter.split(X):
                model.fit(X[train_indices], y[train_indices])
                model.score(X_validation, y_validation)
            """)
        self.walk_script(source)

        assert_not_adds_messages_with_pattern(self, f"{MISSING_VALIDATION_ID}-.*")

    def test_scaled_training_and_validation_data_are_allowed(self) -> None:
        source = dedent("""
            import pandas
            import sklearn.ensemble
            import sklearn.preprocessing

            X_train = pandas.read_csv("training_data.csv")
            y_train = pandas.read_csv("training_labels.csv")
            X_validation = pandas.read_csv("validation_data.csv")
            y_validation = pandas.read_csv("validation_labels.csv")
            scaler = sklearn.preprocessing.StandardScaler()
            X_train_scaled = scaler.fit_transform(X_train)
            X_validation_scaled = scaler.transform(X_validation)
            model = sklearn.ensemble.RandomForestClassifier()
            model.fit(X_train_scaled, y_train)
            model.score(X_validation_scaled, y_validation)
            """)
        self.walk_script(source)

        assert_not_adds_messages_with_pattern(self, f"{MISSING_VALIDATION_ID}-.*")

    def test_scaled_training_and_validation_data_from_same_source_are_reported(self) -> None:
        source = dedent("""
            import pandas
            import sklearn.ensemble
            import sklearn.preprocessing

            X = pandas.read_csv("dataset.csv")
            y = pandas.read_csv("labels.csv")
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
            import pandas
            import sklearn.ensemble
            import sklearn.preprocessing

            X = pandas.read_csv("dataset.csv")
            y = pandas.read_csv("labels.csv")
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
            import pandas
            import sklearn.ensemble
            import sklearn.preprocessing

            X = pandas.read_csv("dataset.csv")
            y = pandas.read_csv("labels.csv")
            y_validation = pandas.read_csv("validation_labels.csv")
            scaler = sklearn.preprocessing.StandardScaler()
            X_train_scaled = scaler.fit_transform(X)
            model = sklearn.ensemble.RandomForestClassifier()
            model.fit(X_train_scaled, y)
            X_validation = pandas.read_csv("validation_dataset.csv")
            model.score(X_validation, y_validation)
            """)
        self.walk_script(source)

        assert_not_adds_messages_with_pattern(self, f"{MISSING_VALIDATION_ID}-.*")

    def test_scoring_on_training_data_is_reported(self) -> None:
        source = dedent("""
            import pandas
            import sklearn.ensemble
            X = pandas.read_csv("dataset.csv")

            y = pandas.read_csv("labels.csv")
            model = sklearn.ensemble.RandomForestClassifier()
            model.fit(X, y)
            model.score(X, y)
            """)
        ast = self.walk_script(source)
        score: nodes.Expr = find_node(ast.body, string_match("model.score"))
        expected = RegexMessageTest.from_node(f"{MISSING_VALIDATION_ID}-.*", score.value)

        assert_adds_messages(self, expected)
