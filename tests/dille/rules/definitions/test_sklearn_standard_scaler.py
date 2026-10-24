"""Class which test ChainIndexingPandasChecker."""

import astroid.nodes as nodes

from tests.resources.resource_management import load_data_based_script
from tests.util.ast_node_finder import find_node, string_match
from tests.util.checker_test_case_with_args import DilleCheckerTestCase
from tests.util.regex_message_test import RegexMessageTest, assert_adds_messages_strict

COLUMN_RULE_ID = "SS-0201"


class TestSklearnStandardScaler(DilleCheckerTestCase):
    """Class which test ChainIndexingPandasChecker."""

    RUN_SAFE = False
    TARGET_RULES = [COLUMN_RULE_ID]

    def test_non_violation_column_names(self):
        """Message should be added if there is a chain indexing on pandas dataframe."""

        script = load_data_based_script("simple_standard_scaler", ["numeric_uniform_dataset"])
        _ = self.walk_script(script)
        got = self.linter.release_messages()
        assert len(got) == 0

    def test_violation_column_names(self):
        """Message should be added if there is a chain indexing on pandas dataframe."""

        script = load_data_based_script("simple_standard_scaler_different_cols", ["numeric_uniform_dataset"])
        ast = self.walk_script(script)

        svc_fit_node_expr: nodes.Expr = find_node(ast.body, is_included_filter=string_match("ss.transform"))
        expected_msg = RegexMessageTest.from_node(
            msg_id_pattern=COLUMN_RULE_ID,
            node=svc_fit_node_expr.value,
        )
        assert_adds_messages_strict(self, expected_msg)
