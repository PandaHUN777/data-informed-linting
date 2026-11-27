from tests.resources.resource_management import load_data_based_script
from tests.util.ast_node_finder import find_node, string_match
from tests.util.checker_test_case_with_args import DilleCheckerTestCase
from tests.util.regex_message_test import RegexMessageTest, assert_adds_messages, assert_not_adds_messages_with_pattern

RULE_ID = "RFC-0109"


class TestNoUnequalFeatureCardinalities(DilleCheckerTestCase):
    RUN_SAFE = False
    TARGET_RULES = [RULE_ID]

    def _single_feature_does_not_violate_rule(self, cardinality: int):
        script = load_data_based_script(
            "simple_rf_feature_cardinality",
            [f"feature_cardinality_{cardinality}", "binary_labels"],
        )
        self.walk_script(script)

        assert_not_adds_messages_with_pattern(self, RULE_ID)

    def test_single_feature_does_not_violate_rule_10(self):
        self._single_feature_does_not_violate_rule(10)

    def test_single_feature_does_not_violate_rule_100(self):
        self._single_feature_does_not_violate_rule(100)

    def test_single_feature_does_not_violate_rule_10000(self):
        self._single_feature_does_not_violate_rule(10000)

    def test_unequal_feature_cardinality_difference_of_10_does_not_violate_rule(self):
        script = load_data_based_script(
            "simple_rf_unequal_feature_cardinalities",
            ["unequal_feature_cardinalities_10", "binary_labels"],
        )
        self.walk_script(script)

        assert_not_adds_messages_with_pattern(self, RULE_ID)

    def test_unequal_feature_cardinality_difference_of_100_violates_rule(self):
        script = load_data_based_script(
            "simple_rf_unequal_feature_cardinalities",
            ["unequal_feature_cardinalities_100", "binary_labels"],
        )
        ast = self.walk_script(script)

        rf_fit_call_expr = find_node(ast.body, is_included_filter=string_match("rf.fit"))
        expected_msg = RegexMessageTest.from_node(msg_id_pattern=RULE_ID, node=rf_fit_call_expr.value)
        assert_adds_messages(self, expected_msg)

    def test_unequal_feature_cardinality_difference_of_10000_violates_rule(self):
        script = load_data_based_script(
            "simple_rf_unequal_feature_cardinalities",
            ["unequal_feature_cardinalities_10000", "binary_labels"],
        )
        ast = self.walk_script(script)

        rf_fit_call_expr = find_node(ast.body, is_included_filter=string_match("rf.fit"))
        expected_msg = RegexMessageTest.from_node(msg_id_pattern=RULE_ID, node=rf_fit_call_expr.value)
        assert_adds_messages(self, expected_msg)

    def test_allows_only_constant_features(self) -> None:
        script = load_data_based_script(
            "simple_rf_unequal_feature_cardinalities",
            ["constant_features", "binary_labels"],
        )
        self.walk_script(script)

        assert_not_adds_messages_with_pattern(self, RULE_ID)

    def test_allows_equal_feature_cardinalities_besides_constant_feature(self) -> None:
        script = load_data_based_script(
            "simple_rf_three_feature_cardinalities",
            ["equal_feature_cardinalities_with_constant_feature", "binary_labels"],
        )
        self.walk_script(script)

        assert_not_adds_messages_with_pattern(self, RULE_ID)

    def test_reports_unequal_feature_cardinalities_besides_constant_feature(self) -> None:
        script = load_data_based_script(
            "simple_rf_three_feature_cardinalities",
            ["unequal_feature_cardinalities_with_constant_feature", "binary_labels"],
        )
        ast = self.walk_script(script)

        rf_fit_call_expr = find_node(ast.body, is_included_filter=string_match("rf.fit"))
        expected_msg = RegexMessageTest.from_node(msg_id_pattern=RULE_ID, node=rf_fit_call_expr.value)
        assert_adds_messages(self, expected_msg)
