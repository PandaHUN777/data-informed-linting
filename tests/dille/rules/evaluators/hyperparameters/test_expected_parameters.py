from textwrap import dedent

from tests.util.ast_node_finder import find_node, string_match
from tests.util.checker_test_case_with_args import DilleCheckerTestCase
from tests.util.regex_message_test import (
    RegexMessageTest,
    assert_adds_messages,
    assert_not_adds_messages_with_pattern,
)

CRITERION_RULE_ID = "RFC-0002"
RANDOM_STATE_RULE_ID = "RFC-0013"
MAX_SAMPLES_BOOTSTRAP_RULE_ID = "RFC-0015"
OOB_SCORE_BOOTSTRAP_RULE_ID = "RFC-0016"


class TestExpectedParameters(DilleCheckerTestCase):
    RUN_SAFE = False
    TARGET_RULES = [
        CRITERION_RULE_ID,
        RANDOM_STATE_RULE_ID,
        MAX_SAMPLES_BOOTSTRAP_RULE_ID,
        OOB_SCORE_BOOTSTRAP_RULE_ID,
    ]

    def test_reports_conditional_parameters_when_bootstrap_is_disabled(self) -> None:
        source = dedent("""
            import sklearn.ensemble

            invalid = sklearn.ensemble.RandomForestClassifier(
                bootstrap=False, max_samples=0.5, oob_score=True
            )
            """)
        ast = self.walk_script(source)

        assert_adds_messages(
            self,
            RegexMessageTest.from_node(
                MAX_SAMPLES_BOOTSTRAP_RULE_ID, find_node(ast.body, string_match("RandomForestClassifier")).value
            ),
            RegexMessageTest.from_node(
                OOB_SCORE_BOOTSTRAP_RULE_ID, find_node(ast.body, string_match("RandomForestClassifier")).value
            ),
        )

    def test_allows_conditional_parameters_when_bootstrap_is_enabled(self) -> None:
        source = dedent("""
            import sklearn.ensemble

            valid = sklearn.ensemble.RandomForestClassifier(
                bootstrap=True, max_samples=0.5, oob_score=True
            )
            """)
        self.walk_script(source)

        assert_not_adds_messages_with_pattern(self, MAX_SAMPLES_BOOTSTRAP_RULE_ID, OOB_SCORE_BOOTSTRAP_RULE_ID)

    def test_allows_unset_conditional_parameters(self) -> None:
        source = dedent("""
            import sklearn.ensemble

            valid = sklearn.ensemble.RandomForestClassifier(bootstrap=False)
            """)
        self.walk_script(source)

        assert_not_adds_messages_with_pattern(self, MAX_SAMPLES_BOOTSTRAP_RULE_ID, OOB_SCORE_BOOTSTRAP_RULE_ID)

    def test_reports_conditional_parameter_with_default_bootstrap(self) -> None:
        source = dedent("""
            import sklearn.ensemble

            invalid = sklearn.ensemble.RandomForestClassifier(criterion="invalid")
            """)
        ast = self.walk_script(source)

        assert_adds_messages(
            self,
            RegexMessageTest.from_node(
                CRITERION_RULE_ID, find_node(ast.body, string_match("RandomForestClassifier")).value
            ),
        )
