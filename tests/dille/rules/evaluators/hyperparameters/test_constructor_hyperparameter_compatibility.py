from textwrap import dedent

from tests.util.ast_node_finder import find_k_nodes, find_node, string_match
from tests.util.checker_test_case_with_args import DilleCheckerTestCase
from tests.util.regex_message_test import (
    RegexMessageTest,
    assert_adds_messages,
    assert_adds_messages_strict,
    assert_not_adds_messages_with_pattern,
)

COMPATIBILITY_RULE_ID = "KNC-0001"


class TestConstructorHyperparameterCompatibility(DilleCheckerTestCase):
    RUN_SAFE = False
    TARGET_RULES = [COMPATIBILITY_RULE_ID]

    def test_reports_incompatible_constructor_hyperparameters(self) -> None:
        source = dedent("""
            import sklearn.neighbors

            weights_model = sklearn.neighbors.KNeighborsClassifier(weights="bad")
            algorithm_model = sklearn.neighbors.KNeighborsClassifier(algorithm="bad")
            metric_model = sklearn.neighbors.KNeighborsClassifier(metric="bad")
            """)
        ast = self.walk_script(source)
        constructors = find_k_nodes(ast.body, 3, string_match("KNeighborsClassifier"))

        assert_adds_messages_strict(
            self,
            *(RegexMessageTest.from_node(COMPATIBILITY_RULE_ID, constructor.value) for constructor in constructors),
        )

    def test_allows_compatible_constructor_hyperparameters(self) -> None:
        source = dedent("""
            import sklearn.neighbors

            model = sklearn.neighbors.KNeighborsClassifier(
                weights="distance", algorithm="brute", metric="euclidean"
            )
            """)
        self.walk_script(source)

        assert_not_adds_messages_with_pattern(self, COMPATIBILITY_RULE_ID)

    def test_reports_only_first_incompatible_constructor_hyperparameter(self) -> None:
        source = dedent("""
            import sklearn.neighbors

            model = sklearn.neighbors.KNeighborsClassifier(weights="bad", algorithm="brute", metric="euclidean")
            """)
        self.walk_script(source)

        messages = self.linter.release_messages()
        assert len(messages) == 1
        assert messages[0].msg_id == COMPATIBILITY_RULE_ID

    def test_reports_only_later_incompatible_constructor_hyperparameter(self) -> None:
        source = dedent("""
            import sklearn.neighbors

            model = sklearn.neighbors.KNeighborsClassifier(weights="distance", algorithm="bad", metric="euclidean")
            """)
        self.walk_script(source)

        messages = self.linter.release_messages()
        assert len(messages) == 1
        assert messages[0].msg_id == COMPATIBILITY_RULE_ID
