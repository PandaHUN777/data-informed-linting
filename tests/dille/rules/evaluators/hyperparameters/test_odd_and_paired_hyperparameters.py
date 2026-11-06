from textwrap import dedent

from dille.rules.decorators import rule
from dille.rules.evaluator import RuleEvaluationContext
from dille.rules.evaluators.hyperparameters.hyperparameters import hyperparameter_is_odd
from tests.util.ast_node_finder import find_node, string_match
from tests.util.checker_test_case_with_args import DilleCheckerTestCase
from tests.util.regex_message_test import RegexMessageTest, assert_adds_messages, assert_not_adds_messages_with_pattern

ODD_RULE_ID = "KNC-0007"
EVEN_RULE_ID = "TEST-HP-0001"


@rule(
    rule_id=EVEN_RULE_ID,
    api_endpoint="sklearn.neighbors.KNeighborsClassifier",
    tags=["hyperparameter", "test"],
)
def hyperparameter_must_be_even(context: RuleEvaluationContext) -> bool:
    return not hyperparameter_is_odd(context, "n_neighbors")


class TestOddAndPairedHyperparameters(DilleCheckerTestCase):
    RUN_SAFE = False
    TEST_RULES = [hyperparameter_must_be_even]
    TARGET_RULES = [ODD_RULE_ID, EVEN_RULE_ID]

    def test_allows_odd_value_for_odd_evaluator(self) -> None:
        source = dedent("""
            import sklearn.neighbors

            model = sklearn.neighbors.KNeighborsClassifier(n_neighbors=5)
            """)
        self.walk_script(source)

        assert_not_adds_messages_with_pattern(self, ODD_RULE_ID)

    def test_reports_even_value_for_odd_evaluator(self) -> None:
        source = dedent("""
            import sklearn.neighbors

            model = sklearn.neighbors.KNeighborsClassifier(n_neighbors=4)
            """)
        ast = self.walk_script(source)

        assert_adds_messages(
            self, RegexMessageTest.from_node(ODD_RULE_ID, find_node(ast.body, string_match("n_neighbors")).value)
        )

    def test_allows_even_value_for_even_evaluator(self) -> None:
        source = dedent("""
            import sklearn.neighbors

            model = sklearn.neighbors.KNeighborsClassifier(n_neighbors=4)
            """)
        self.walk_script(source)

        assert_not_adds_messages_with_pattern(self, EVEN_RULE_ID)

    def test_reports_odd_value_for_even_evaluator(self) -> None:
        source = dedent("""
            import sklearn.neighbors

            model = sklearn.neighbors.KNeighborsClassifier(n_neighbors=5)
            """)
        ast = self.walk_script(source)

        assert_adds_messages(
            self, RegexMessageTest.from_node(EVEN_RULE_ID, find_node(ast.body, string_match("n_neighbors")).value)
        )
