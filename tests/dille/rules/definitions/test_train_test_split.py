from textwrap import dedent

from dille.rules.evaluators.sklearn_endpoint_sets import ILLEGAL_STATEFUL_TRANSFORMATION_ENDPOINTS
from tests.util.ast_node_finder import find_node, string_match
from tests.util.checker_test_case_with_args import DilleCheckerTestCase
from tests.util.regex_message_test import RegexMessageTest, assert_adds_messages

ILLEGAL_TRANNSFORMATION_ID = "TTS-0201"


class TestSklearnTrainTestSplit(DilleCheckerTestCase):
    RUN_SAFE = False
    TARGET_RULES = [ILLEGAL_TRANNSFORMATION_ID]

    def test_report_illegal_stateful_transformation(self) -> None:
        transformation_endpoint = "sklearn.preprocessing.StandardScaler.fit_transform"
        assert transformation_endpoint in ILLEGAL_STATEFUL_TRANSFORMATION_ENDPOINTS
        source = dedent("""
            import pandas
            import sklearn.model_selection
            import sklearn.preprocessing

            X = pandas.read_csv("my_data.csv")
            y = pandas.read_csv("my_labels.csv")

            transformer = sklearn.preprocessing.StandardScaler()
            X = transformer.fit_transform(X)
            X_train, X_test, y_train, y_test = sklearn.model_selection.train_test_split(X, y)
            """)
        ast = self.walk_script(source)
        split = find_node(ast.body, string_match("train_test_split"))

        assert_adds_messages(self, RegexMessageTest.from_node(ILLEGAL_TRANNSFORMATION_ID, split.value))
