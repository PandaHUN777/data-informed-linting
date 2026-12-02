from pathlib import Path
from textwrap import dedent

from astroid import nodes

from dille.ast_transformation.transform import preprocess_pycode
from tests.util.ast_node_finder import find_node, string_match
from tests.util.checker_test_case_with_args import DilleCheckerTestCase
from tests.util.regex_message_test import RegexMessageTest, assert_adds_messages, assert_not_adds_messages_with_pattern

_USE_VALIDATION_DATA_ID = "RFC-0207"
_USE_VALIDATION_DATA_ID_PATTERN = f"{_USE_VALIDATION_DATA_ID}-.*"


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

        assert_not_adds_messages_with_pattern(self, _USE_VALIDATION_DATA_ID_PATTERN)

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

        assert_not_adds_messages_with_pattern(self, _USE_VALIDATION_DATA_ID_PATTERN)

    def test_allows_same_method_on_distinct_files(self) -> None:
        source = dedent("""
            import pandas
            import sklearn.ensemble

            train_data = pandas.read_csv("train.csv")
            test_data = pandas.read_csv("test.csv")
            y = pandas.read_csv("labels.csv")
            train_data = train_data.drop(columns=["Name"])
            test_data = test_data.drop(columns=["Name"])
            model = sklearn.ensemble.RandomForestClassifier()
            model.fit(train_data, y)
            predictions = model.predict(test_data)
            """)
        self.walk_script(source)

        assert_not_adds_messages_with_pattern(self, _USE_VALIDATION_DATA_ID_PATTERN)

    def test_allows_same_method_on_distinct_rows_of_one_file(self) -> None:
        source = dedent("""
            import pandas
            import sklearn.ensemble

            df = pandas.read_csv("dataset.csv")
            train_df = df.iloc[:800]
            valid_df = df.iloc[800:]
            X_train = train_df.drop(["Class"], axis=1)
            X_valid = valid_df.drop(["Class"], axis=1)
            y_train = train_df["Class"]
            model = sklearn.ensemble.RandomForestClassifier()
            model.fit(X_train, y_train)
            predictions = model.predict(X_valid)
            """)
        self.walk_script(source)

        assert_not_adds_messages_with_pattern(self, _USE_VALIDATION_DATA_ID_PATTERN)

    def test_allows_same_argumentless_method_on_distinct_files(self) -> None:
        source = dedent("""
            import pandas
            import sklearn.ensemble

            train_data = pandas.read_csv("train.csv")
            test_data = pandas.read_csv("test.csv")
            y = pandas.read_csv("labels.csv")
            X_train = train_data.to_numpy()
            X_test = test_data.to_numpy()
            model = sklearn.ensemble.RandomForestClassifier()
            model.fit(X_train, y)
            predictions = model.predict(X_test)
            """)
        self.walk_script(source)

        assert_not_adds_messages_with_pattern(self, _USE_VALIDATION_DATA_ID_PATTERN)

    def test_allows_same_single_argument_method_on_distinct_files(self) -> None:
        source = dedent("""
            import pandas
            import sklearn.ensemble

            train_data = pandas.read_csv("train.csv")
            test_data = pandas.read_csv("test.csv")
            y = pandas.read_csv("labels.csv")
            X_train = train_data.fillna(0)
            X_test = test_data.fillna(0)
            model = sklearn.ensemble.RandomForestClassifier()
            model.fit(X_train, y)
            predictions = model.predict(X_test)
            """)
        self.walk_script(source)

        assert_not_adds_messages_with_pattern(self, _USE_VALIDATION_DATA_ID_PATTERN)

    def test_allows_same_method_on_attributes_of_distinct_files(self) -> None:
        source = dedent("""
            import pandas
            import sklearn.ensemble

            train_data = pandas.read_csv("train.csv")
            test_data = pandas.read_csv("test.csv")
            y = pandas.read_csv("labels.csv")
            X_train = train_data.values.astype("float32")
            X_test = test_data.values.astype("float32")
            model = sklearn.ensemble.RandomForestClassifier()
            model.fit(X_train, y)
            predictions = model.predict(X_test)
            """)
        self.walk_script(source)

        assert_not_adds_messages_with_pattern(self, _USE_VALIDATION_DATA_ID_PATTERN)

    def test_allows_same_in_place_method_on_distinct_files(self, tmp_path: Path) -> None:
        # The in-place calls only reach the rule as assignments after the analysis preprocessing.
        source = dedent("""
            import pandas
            import sklearn.ensemble

            train_data = pandas.read_csv("train.csv")
            train_data.drop(columns=["Name", "Ticket", "Cabin"], inplace=True)
            test_data = pandas.read_csv("test.csv")
            test_data.drop(columns=["Name", "Ticket", "Cabin"], inplace=True)
            features = ["Sex", "Pclass", "Fare"]
            X = pandas.get_dummies(train_data[features])
            X_test = pandas.get_dummies(test_data[features])
            y = train_data["Survived"]
            model = sklearn.ensemble.RandomForestClassifier()
            model.fit(X, y)
            predictions = model.predict(X_test)
            """)
        preprocessed_source, _ = preprocess_pycode(source, tmp_path)
        self.walk_script(preprocessed_source)

        assert_not_adds_messages_with_pattern(self, _USE_VALIDATION_DATA_ID_PATTERN)

    def test_reports_same_method_on_training_data(self) -> None:
        source = dedent("""
            import pandas
            import sklearn.ensemble

            X = pandas.read_csv("dataset.csv")
            y = pandas.read_csv("labels.csv")
            X_train = X.drop(columns=["Class"])
            X_validation = X.drop(columns=["Class"])
            model = sklearn.ensemble.RandomForestClassifier()
            model.fit(X_train, y)
            predictions = model.predict(X_validation)
            """)
        ast = self.walk_script(source)
        prediction: nodes.Assign = find_node(ast.body, string_match("model.predict"))
        expected = RegexMessageTest.from_node(_USE_VALIDATION_DATA_ID_PATTERN, prediction.value)

        assert_adds_messages(self, expected)
