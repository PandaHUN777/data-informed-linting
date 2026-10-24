from unittest.mock import patch
from textwrap import dedent

from dille.tracing.property_resolver import PropertyResolver
from tests.resources.resource_management import load_data_based_script
from tests.util.ast_node_finder import find_node, string_match
from tests.util.checker_test_case_with_args import DilleCheckerTestCase
from tests.util.regex_message_test import (RegexMessageTest, assert_adds_messages, assert_not_adds_messages_with_pattern,
                                           assert_adds_messages,
                                           assert_adds_messages_from,
                                           assert_not_adds_messages_from,
                                           assert_not_adds_messages_with_pattern,)

MAX_SAMPLES_RULE_ID = "RFC-0104"
UNCONSTRAINED_TREES_RULE_ID = "RFC-0106"
DISPROPORTIONATE_FEATURE_COUNT_RULE_ID = "RFC-0107"
IMBALANCE_RULE_ID = "RFC-0102"
NONLEAKY_RULE_ID = "RFC-0202-3"
TRAIN_TEST_RULE_ID = "RFC-0203-3"
HUGE_FOREST = "RFC-0017"


class TestRandomForestClassifier(DilleCheckerTestCase):
    RUN_SAFE = False
    TARGET_RULES = [
        MAX_SAMPLES_RULE_ID,
        UNCONSTRAINED_TREES_RULE_ID,
        DISPROPORTIONATE_FEATURE_COUNT_RULE_ID,
        IMBALANCE_RULE_ID, NONLEAKY_RULE_ID,
        TRAIN_TEST_RULE_ID, HUGE_FOREST,
    ]

    def test_reports_max_samples_at_threshold(self) -> None:
        script = load_data_based_script("simple_rf", ["numeric_uniform_dataset", "binary_labels"])
        script = script.replace("max_samples=0.6", "max_samples=0.8")
        ast = self.walk_script(script)
        fit = find_node(ast.body, string_match("rf.fit"))

        assert_adds_messages(self, RegexMessageTest.from_node(MAX_SAMPLES_RULE_ID, fit.value))

    def test_allows_max_samples_below_threshold(self) -> None:
        script = load_data_based_script("simple_rf", ["numeric_uniform_dataset", "binary_labels"])
        self.walk_script(script)

        assert_not_adds_messages_with_pattern(self, MAX_SAMPLES_RULE_ID)

    def test_allows_unconstrained_trees_for_small_data(self) -> None:
        script = load_data_based_script("simple_rf", ["numeric_uniform_dataset", "binary_labels"])
        self.walk_script(script)

        assert_not_adds_messages_with_pattern(self, UNCONSTRAINED_TREES_RULE_ID)

    def test_reports_unconstrained_trees_for_large_data(self) -> None:
        script = load_data_based_script("simple_rf", ["numeric_uniform_dataset", "binary_labels"])
        original_get_property = PropertyResolver.get_property

        def get_property(*args, **kwargs):
            if kwargs.get("property") == "row_count":
                return 100_000
            return original_get_property(*args, **kwargs)

        with patch.object(PropertyResolver, "get_property", get_property):
            ast = self.walk_script(script)
        fit = find_node(ast.body, string_match("rf.fit"))

        assert_adds_messages(self, RegexMessageTest.from_node(UNCONSTRAINED_TREES_RULE_ID, fit.value))

    def test_allows_disproportionate_feature_count_for_narrow_data(self) -> None:
        script = load_data_based_script("simple_rf", ["numeric_uniform_dataset", "binary_labels"])
        self.walk_script(script)

        assert_not_adds_messages_with_pattern(self, DISPROPORTIONATE_FEATURE_COUNT_RULE_ID)

    def test_reports_disproportionate_feature_count_for_wide_data(self) -> None:
        script = load_data_based_script("simple_rf", ["numeric_uniform_dataset", "binary_labels"])
        original_get_property = PropertyResolver.get_property

        def get_property(*args, **kwargs):
            if kwargs.get("property") == "column_count":
                return 500
            return original_get_property(*args, **kwargs)

        with patch.object(PropertyResolver, "get_property", get_property):
            ast = self.walk_script(script)
        fit = find_node(ast.body, string_match("rf.fit"))

        assert_adds_messages(self, RegexMessageTest.from_node(DISPROPORTIONATE_FEATURE_COUNT_RULE_ID, fit.value))

    def test_non_violate_rf_class_imbalance(self):
        """Message should be added if there is a chain indexing on pandas dataframe."""

        script = load_data_based_script("simple_rf", ["numeric_uniform_dataset", "binary_labels"])
        _ = self.walk_script(script)
        assert_not_adds_messages_with_pattern(self, IMBALANCE_RULE_ID)

    def test_violate_rf_class_imbalance(self):
        """Message should be added if there is a chain indexing on pandas dataframe."""

        script = load_data_based_script("simple_rf", ["numeric_uniform_dataset", "imbalanced_binary_labels"])
        ast = self.walk_script(script)

        rf_fit_call_expr = find_node(ast.body, is_included_filter=string_match("rf.fit"))
        expected_msg = RegexMessageTest.from_node(msg_id_pattern=IMBALANCE_RULE_ID, node=rf_fit_call_expr.value)
        assert_adds_messages(self, expected_msg)

    def test_identical_train_an_test_pipelines_is_correct(self):
        """Message should be added if there is a chain indexing on pandas dataframe."""

        script = load_data_based_script("simple_rf_3", ["numeric_uniform_dataset", "binary_labels"])
        _ = self.walk_script(script)
        assert_not_adds_messages_with_pattern(self, NONLEAKY_RULE_ID)

    def test_identical_train_an_test_pipelines_is_incorrect(self):
        """Message should be added if there is a chain indexing on pandas dataframe."""

        script = load_data_based_script("simple_rf_2", ["numeric_uniform_dataset", "binary_labels"])
        ast = self.walk_script(script)

        rf_predict_call_expr: nodes.Expr = find_node(ast.body, is_included_filter=string_match("rf.predict"))
        expected_msg = RegexMessageTest.from_node(
            msg_id_pattern=NONLEAKY_RULE_ID, node=rf_predict_call_expr.value
        )  # type: ignore
        assert_adds_messages(self, expected_msg)

    def test_rf_train_test_split_with_train_data(self):
        """Tests whether the train-test-split fault is detected when the data is not split."""

        script = load_data_based_script("simple_rf_train_test_split", ["numeric_uniform_dataset", "binary_labels"])
        ast = self.walk_script(script)

        split_call_expr: nodes.Expr = find_node(ast.body, is_included_filter=string_match("rf3.predict"))
        expected_msg_3 = RegexMessageTest.from_node(msg_id_pattern=TRAIN_TEST_RULE_ID, node=split_call_expr.value)
        got_msg = self.linter.release_messages()
        assert_not_adds_messages_from(got_msg, expected_msg_3)

    def test_rf_train_test_split_no_random_split(self):
        """Tests whether the train-test-split fault is not detected when the data is split."""
        script = load_data_based_script("simple_rf_train_test_split", ["numeric_uniform_dataset", "binary_labels"])
        ast = self.walk_script(script)

        got_msg = self.linter.release_messages()

        # Violation unsplit data.
        rf_predict_call_expr: nodes.Expr = find_node(
            ast.body,
            is_included_filter=string_match("rf1.predict"),
        )
        expected_msg_1 = RegexMessageTest.from_node(msg_id_pattern=TRAIN_TEST_RULE_ID, node=rf_predict_call_expr.value)
        assert_adds_messages_from(got_msg, expected_msg_1)

    def test_rf_train_test_split_with_random_split(self):
        """
        Tests whether the train-test-split fault is not detected when the data is
        split, and the train data is used to evaluate.
        """
        script = load_data_based_script("simple_rf_train_test_split", ["numeric_uniform_dataset", "binary_labels"])
        ast = self.walk_script(script)

        got_msg = self.linter.release_messages()

        # Non-violation split data.
        rf_fit_call_expr: nodes.Expr = find_node(ast.body, string_match("rf2.fit"))
        expected_msg_2 = RegexMessageTest.from_node(msg_id_pattern=TRAIN_TEST_RULE_ID, node=rf_fit_call_expr.value)
        assert_not_adds_messages_from(got_msg, expected_msg_2)

    def test_multi_split_rf(self):
        script = load_data_based_script("multi_fit_rf", ["numeric_uniform_dataset", "binary_labels"])
        ast = self.walk_script(script)
        got_msg = self.linter.release_messages()

        # pred_node = ast.body[16]
        rf_fit_call_expr: nodes.Expr = find_node(ast.body, is_included_filter=string_match("rf2.predict"))
        unexpected_msg = RegexMessageTest.from_node(msg_id_pattern=NONLEAKY_RULE_ID, node=rf_fit_call_expr.value)
        assert_not_adds_messages_from(got_msg, unexpected_msg)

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
