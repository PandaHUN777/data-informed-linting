from textwrap import dedent

from tests.util.ast_node_finder import find_node, string_match
from tests.util.checker_test_case_with_args import DilleCheckerTestCase
from tests.util.regex_message_test import RegexMessageTest, assert_adds_messages, assert_not_adds_messages_with_pattern

HUGE_FOREST = "RFC-0017"


class TestHyperparameterMustBeLessThan(DilleCheckerTestCase):
    RUN_SAFE = False
    TARGET_RULES = [HUGE_FOREST]

    def test_reports_huge_forest_at_threshold(self) -> None:
        source = dedent("""
            import sklearn.ensemble

            model = sklearn.ensemble.RandomForestClassifier(n_estimators=1000)
            """)
        ast = self.walk_script(source)
        constructor = find_node(ast.body, string_match("RandomForestClassifier"))

        assert_adds_messages(self, RegexMessageTest.from_node(HUGE_FOREST, constructor.value))

    def test_allows_forest_below_threshold(self) -> None:
        source = dedent("""
            import sklearn.ensemble

            model = sklearn.ensemble.RandomForestClassifier(n_estimators=999)
            """)
        self.walk_script(source)

        assert_not_adds_messages_with_pattern(self, HUGE_FOREST)
