from textwrap import dedent

from tests.util.ast_node_finder import find_node, string_match
from tests.util.checker_test_case_with_args import DilleCheckerTestCase
from tests.util.regex_message_test import (
    RegexMessageTest,
    assert_adds_messages,
    assert_not_adds_messages_with_pattern,
)

CONSTANT_PARAMETER_RULE_ID = "RFC-0010"


class TestConstantHyperparameter(DilleCheckerTestCase):
    RUN_SAFE = False
    TARGET_RULES = [CONSTANT_PARAMETER_RULE_ID]

    def test_allows_constant_class_weight(self) -> None:
        source = dedent("""
            import sklearn.ensemble

            model = sklearn.ensemble.RandomForestClassifier(class_weight="balanced")
            """)
        self.walk_script(source)

        assert_not_adds_messages_with_pattern(self, CONSTANT_PARAMETER_RULE_ID)

    def test_reports_non_constant_class_weight(self) -> None:
        source = dedent("""
            import sklearn.ensemble

            model = sklearn.ensemble.RandomForestClassifier(class_weight="bad")
            """)
        ast = self.walk_script(source)

        assert_adds_messages(
            self,
            RegexMessageTest.from_node(
                CONSTANT_PARAMETER_RULE_ID, find_node(ast.body, string_match("RandomForestClassifier")).value
            ),
        )
