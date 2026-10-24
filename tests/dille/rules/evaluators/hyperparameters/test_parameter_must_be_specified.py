from textwrap import dedent

from tests.util.ast_node_finder import find_node, string_match
from tests.util.checker_test_case_with_args import DilleCheckerTestCase
from tests.util.regex_message_test import (
    RegexMessageTest,
    assert_adds_messages,
    assert_not_adds_messages_with_pattern,
)

MAX_DEPTH_RULE_ID = "DTC-0001"
MIN_SAMPLES_LEAF_RULE_ID = "DTC-0002"


class TestParameterMustBeSpecified(DilleCheckerTestCase):
    RUN_SAFE = False
    TARGET_RULES = [MAX_DEPTH_RULE_ID, MIN_SAMPLES_LEAF_RULE_ID]

    def test_reports_missing_required_parameters(self) -> None:
        source = dedent("""
            import sklearn.tree

            model = sklearn.tree.DecisionTreeClassifier()
            """)
        ast = self.walk_script(source)
        constructor = find_node(ast.body, string_match("DecisionTreeClassifier"))

        assert_adds_messages(
            self,
            RegexMessageTest.from_node(MAX_DEPTH_RULE_ID, constructor.value),
            RegexMessageTest.from_node(MIN_SAMPLES_LEAF_RULE_ID, constructor.value),
        )

    def test_allows_specified_required_parameters(self) -> None:
        source = dedent("""
            import sklearn.tree

            model = sklearn.tree.DecisionTreeClassifier(max_depth=4, min_samples_leaf=2)
            """)
        self.walk_script(source)

        assert_not_adds_messages_with_pattern(self, MAX_DEPTH_RULE_ID, MIN_SAMPLES_LEAF_RULE_ID)
