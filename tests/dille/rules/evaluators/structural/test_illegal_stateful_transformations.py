from textwrap import dedent

import pytest

from dille.rules.evaluators.sklearn_endpoint_sets import ILLEGAL_STATEFUL_TRANSFORMATION_ENDPOINTS
from tests.util.ast_node_finder import find_node, string_match
from tests.util.checker_test_case_with_args import DilleCheckerTestCase
from tests.util.regex_message_test import RegexMessageTest, assert_adds_messages, assert_not_adds_messages_with_pattern

ILLEGAL_TRANNSFORMATION_ID = "TTS-0201"


class TestIllegalTransformations(DilleCheckerTestCase):
    RUN_SAFE = False
    TARGET_RULES = [ILLEGAL_TRANNSFORMATION_ID]

    @pytest.mark.parametrize("transformation_endpoint", ILLEGAL_STATEFUL_TRANSFORMATION_ENDPOINTS)
    def test_all_illegal_stateful_transformation_endpoints_are_reported(self, transformation_endpoint: str) -> None:
        transformer_type, method = transformation_endpoint.rsplit(".", maxsplit=1)
        source = dedent(f"""
            import sklearn
            import sklearn.model_selection

            transformer = {transformer_type}()
            X = transformer.{method}(X)
            X_train, X_test, y_train, y_test = sklearn.model_selection.train_test_split(X, y)
            """)
        ast = self.walk_script(source)
        split = find_node(ast.body, string_match("train_test_split"))

        assert_adds_messages(self, RegexMessageTest.from_node(ILLEGAL_TRANNSFORMATION_ID, split.value))

    def test_stateful_transformation_before_split_is_reported(self) -> None:
        source = dedent("""
            import sklearn.model_selection
            import sklearn.preprocessing

            scaler = sklearn.preprocessing.StandardScaler()
            X = scaler.fit_transform(X[["x1"]])
            X_train, X_test, y_train, y_test = sklearn.model_selection.train_test_split(X, y)
            """)
        ast = self.walk_script(source)
        split = find_node(ast.body, string_match("train_test_split"))

        assert_adds_messages(self, RegexMessageTest.from_node(ILLEGAL_TRANNSFORMATION_ID, split.value))

    def test_legal_transformation_before_split_is_allowed(self) -> None:
        source = dedent("""
            import sklearn.model_selection
            import sklearn.preprocessing

            encoder = sklearn.preprocessing.LabelEncoder()
            y = encoder.fit_transform(y)
            X_train, X_test, y_train, y_test = sklearn.model_selection.train_test_split(X, y)
            """)
        self.walk_script(source)

        assert_not_adds_messages_with_pattern(self, ILLEGAL_TRANNSFORMATION_ID)

    @pytest.mark.parametrize("encoder", ["OneHotEncoder", "OrdinalEncoder"])
    def test_predictor_encoder_before_split_is_allowed(self, encoder: str) -> None:
        source = dedent(f"""
            import sklearn.model_selection
            import sklearn.preprocessing

            encoder = sklearn.preprocessing.{encoder}()
            X = encoder.fit_transform(X)
            X_train, X_test, y_train, y_test = sklearn.model_selection.train_test_split(X, y)
            """)
        self.walk_script(source)

        assert_not_adds_messages_with_pattern(self, ILLEGAL_TRANNSFORMATION_ID)

    def test_illegal_transformation_before_legal_transformation_is_reported(self) -> None:
        source = dedent("""
            import sklearn.model_selection
            import sklearn.preprocessing

            scaler = sklearn.preprocessing.StandardScaler()
            encoder = sklearn.preprocessing.LabelEncoder()
            X = scaler.fit_transform(X[["x1"]])
            X = encoder.fit_transform(X)
            X_train, X_test, y_train, y_test = sklearn.model_selection.train_test_split(X, y)
            """)
        ast = self.walk_script(source)
        split = find_node(ast.body, string_match("train_test_split"))

        assert_adds_messages(self, RegexMessageTest.from_node(ILLEGAL_TRANNSFORMATION_ID, split.value))

    def test_transformation_after_split_is_allowed(self) -> None:
        source = dedent("""
            import sklearn.model_selection
            import sklearn.preprocessing

            X_train, X_test, y_train, y_test = sklearn.model_selection.train_test_split(X, y)
            scaler = sklearn.preprocessing.StandardScaler()
            X_train = scaler.fit_transform(X_train)
            """)
        self.walk_script(source)

        assert_not_adds_messages_with_pattern(self, ILLEGAL_TRANNSFORMATION_ID)

    def test_transformation_on_unrelated_data_is_allowed(self) -> None:
        source = dedent("""
            import sklearn.model_selection
            import sklearn.preprocessing

            scaler = sklearn.preprocessing.StandardScaler()
            unrelated = scaler.fit_transform(unrelated)
            X_train, X_test, y_train, y_test = sklearn.model_selection.train_test_split(X, y)
            """)
        self.walk_script(source)

        assert_not_adds_messages_with_pattern(self, ILLEGAL_TRANNSFORMATION_ID)

    def test_each_illegal_split_input_is_reported(self) -> None:
        source = dedent("""
            import sklearn.model_selection
            import sklearn.preprocessing

            scaler_x = sklearn.preprocessing.StandardScaler()
            scaler_y = sklearn.preprocessing.StandardScaler()
            scaler_z = sklearn.preprocessing.StandardScaler()
            x = scaler_x.fit_transform(x)
            y = scaler_y.fit_transform(y)
            z = scaler_z.fit_transform(z)
            a_train, a_test, b_train, b_test, c_train, c_test = sklearn.model_selection.train_test_split(x, y, z)
            """)
        ast = self.walk_script(source)
        split = find_node(ast.body, string_match("train_test_split"))

        expected = RegexMessageTest.from_node(ILLEGAL_TRANNSFORMATION_ID, split.value)
        assert_adds_messages(self, expected, expected, expected)

    def test_transformation_before_selected_feature_is_reported(self) -> None:
        source = dedent("""
            import sklearn.model_selection
            import sklearn.preprocessing

            scaler = sklearn.preprocessing.StandardScaler()
            X = scaler.fit_transform(X[["x1"]])
            X = X[["x1"]]
            X_train, X_test, y_train, y_test = sklearn.model_selection.train_test_split(X, y)
            """)
        ast = self.walk_script(source)
        split = find_node(ast.body, string_match("train_test_split"))

        assert_adds_messages(self, RegexMessageTest.from_node(ILLEGAL_TRANNSFORMATION_ID, split.value))

    def test_transformation_on_single_column_before_split_is_reported(self) -> None:
        source = dedent("""
            import sklearn.model_selection
            import sklearn.preprocessing

            scaler = sklearn.preprocessing.StandardScaler()
            X["x1"] = scaler.fit_transform(X["x1"])
            X_train, X_test, y_train, y_test = sklearn.model_selection.train_test_split(X, y)
            """)
        ast = self.walk_script(source)
        split = find_node(ast.body, string_match("train_test_split"))

        assert_adds_messages(self, RegexMessageTest.from_node(ILLEGAL_TRANNSFORMATION_ID, split.value))

    def test_transformation_on_unselected_feature_is_allowed(self) -> None:
        source = dedent("""
            import sklearn.model_selection
            import sklearn.preprocessing

            scaler = sklearn.preprocessing.StandardScaler()
            X = scaler.fit_transform(X[["x1"]])
            X = X[["x2"]]
            X_train, X_test, y_train, y_test = sklearn.model_selection.train_test_split(X, y)
            """)
        self.walk_script(source)

        assert_not_adds_messages_with_pattern(self, ILLEGAL_TRANNSFORMATION_ID)

    def test_transformation_before_named_selected_feature_is_reported(self) -> None:
        source = dedent("""
            import sklearn.model_selection
            import sklearn.preprocessing

            cols = ["x1"]
            scaler = sklearn.preprocessing.StandardScaler()
            X = scaler.fit_transform(X[cols])
            X = X[cols]
            X_train, X_test, y_train, y_test = sklearn.model_selection.train_test_split(X, y)
            """)
        ast = self.walk_script(source)
        split = find_node(ast.body, string_match("train_test_split"))

        assert_adds_messages(self, RegexMessageTest.from_node(ILLEGAL_TRANNSFORMATION_ID, split.value))

    def test_transformation_before_named_unselected_feature_is_allowed(self) -> None:
        source = dedent("""
            import sklearn.model_selection
            import sklearn.preprocessing

            transformed_cols = ["x1"]
            selected_cols = ["x2"]
            scaler = sklearn.preprocessing.StandardScaler()
            X = scaler.fit_transform(X[transformed_cols])
            X = X[selected_cols]
            X_train, X_test, y_train, y_test = sklearn.model_selection.train_test_split(X, y)
            """)
        self.walk_script(source)

        assert_not_adds_messages_with_pattern(self, ILLEGAL_TRANNSFORMATION_ID)
