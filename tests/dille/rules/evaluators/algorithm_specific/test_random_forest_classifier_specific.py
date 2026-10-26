# from textwrap import dedent

# from dille.rules.evaluators.sklearn_endpoint_sets import ALL_EVALUATION_METRIC_FUNCTIONS
# from tests.util.ast_node_finder import find_k_nodes, find_node, string_match
from tests.util.checker_test_case_with_args import DilleCheckerTestCase

# from tests.util.regex_message_test import RegexMessageTest, assert_adds_messages, assert_not_adds_messages_with_pattern

RF_SPECIFIC_ID = ""


class TestRandomForestClassifierSpecific(DilleCheckerTestCase):
    RUN_SAFE = False
    TARGET_RULES = [RF_SPECIFIC_ID]

    def test_case(self) -> None:
        assert True
