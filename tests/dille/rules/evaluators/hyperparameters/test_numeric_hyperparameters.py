from textwrap import dedent

from tests.util.ast_node_finder import find_node, string_match
from tests.util.checker_test_case_with_args import DilleCheckerTestCase
from tests.util.regex_message_test import (
    RegexMessageTest,
    assert_adds_messages,
    assert_not_adds_messages_with_pattern,
)

LESS_THAN_RULE_ID = "RFC-0017"
GREATER_THAN_RULE_ID = "RFC-0001"
LOWER_BOUND_RULE_ID = "DTC-0005"
UPPER_BOUND_RULE_ID = "DTC-0003"
LEAF_BOUND_RULE_ID = "DTC-0004"
FEATURE_RANGE_RULE_ID = "MMS-0001"


class TestNumericHyperparameters(DilleCheckerTestCase):
    RUN_SAFE = False
    TARGET_RULES = [
        LESS_THAN_RULE_ID,
        GREATER_THAN_RULE_ID,
        LOWER_BOUND_RULE_ID,
        UPPER_BOUND_RULE_ID,
        LEAF_BOUND_RULE_ID,
        FEATURE_RANGE_RULE_ID,
    ]

    def test_reports_value_equal_to_exclusive_less_than_bound(self) -> None:
        source = dedent("""
            import sklearn.ensemble

            forest = sklearn.ensemble.RandomForestClassifier(n_estimators=1000)
            """)
        ast = self.walk_script(source)
        constructor = find_node(ast.body, string_match("n_estimators"))
        assert_adds_messages(
            self,
            RegexMessageTest.from_node(LESS_THAN_RULE_ID, constructor.value),
        )

    def test_allows_value_below_exclusive_less_than_bound(self) -> None:
        source = dedent("""
            import sklearn.ensemble

            forest = sklearn.ensemble.RandomForestClassifier(n_estimators=999)
            """)
        self.walk_script(source)

        assert_not_adds_messages_with_pattern(self, LESS_THAN_RULE_ID)

    def test_reports_value_below_exclusive_greater_than_bound(self) -> None:
        source = dedent("""
            import sklearn.ensemble

            forest = sklearn.ensemble.RandomForestClassifier(n_estimators=0)
            """)
        ast = self.walk_script(source)

        assert_adds_messages(
            self,
            RegexMessageTest.from_node(GREATER_THAN_RULE_ID, find_node(ast.body, string_match("n_estimators")).value),
        )

    def test_allows_value_above_exclusive_greater_than_bound(self) -> None:
        source = dedent("""
            import sklearn.ensemble

            forest = sklearn.ensemble.RandomForestClassifier(n_estimators=1)
            """)
        self.walk_script(source)

        assert_not_adds_messages_with_pattern(self, GREATER_THAN_RULE_ID)

    def test_reports_value_equal_to_inclusive_greater_than_bound(self) -> None:
        source = dedent("""
            import sklearn.tree

            tree = sklearn.tree.DecisionTreeClassifier(max_depth=1, min_samples_leaf=1, min_samples_split=1)
            """)
        ast = self.walk_script(source)

        assert_adds_messages(
            self,
            RegexMessageTest.from_node(LOWER_BOUND_RULE_ID, find_node(ast.body, string_match("min_samples_split")).value),
        )

    def test_allows_value_above_inclusive_greater_than_bound(self) -> None:
        source = dedent("""
            import sklearn.tree

            tree = sklearn.tree.DecisionTreeClassifier(max_depth=1, min_samples_leaf=1, min_samples_split=2)
            """)
        self.walk_script(source)

        assert_not_adds_messages_with_pattern(self, LOWER_BOUND_RULE_ID)

    def test_reports_value_equal_to_exclusive_less_than_leaf_bound(self) -> None:
        source = dedent("""
            import sklearn.tree

            tree = sklearn.tree.DecisionTreeClassifier(max_depth=1, min_samples_leaf=5, min_samples_split=2)
            """)
        ast = self.walk_script(source)

        assert_adds_messages(
            self,
            RegexMessageTest.from_node(LEAF_BOUND_RULE_ID, find_node(ast.body, string_match("min_samples_leaf")).value),
        )

    def test_allows_value_below_exclusive_less_than_leaf_bound(self) -> None:
        source = dedent("""
            import sklearn.tree

            tree = sklearn.tree.DecisionTreeClassifier(max_depth=1, min_samples_leaf=4, min_samples_split=2)
            """)
        self.walk_script(source)

        assert_not_adds_messages_with_pattern(self, LEAF_BOUND_RULE_ID)

    def test_reports_non_increasing_parameter_pair(self) -> None:
        source = dedent("""
            import sklearn.preprocessing

            feature_range = (1, 0)
            scaler = sklearn.preprocessing.MinMaxScaler(feature_range=feature_range)
            """)
        ast = self.walk_script(source)

        assert_adds_messages(
            self,
            RegexMessageTest.from_node(
                FEATURE_RANGE_RULE_ID, find_node(ast.body, string_match("MinMaxScaler")).value
            ),
        )

    def test_allows_increasing_parameter_pair(self) -> None:
        source = dedent("""
            import sklearn.preprocessing

            scaler = sklearn.preprocessing.MinMaxScaler(feature_range=(0, 1))
            """)
        self.walk_script(source)

        assert_not_adds_messages_with_pattern(self, FEATURE_RANGE_RULE_ID)
