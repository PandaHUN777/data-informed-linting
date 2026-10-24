from textwrap import dedent

from tests.util.ast_node_finder import find_node, string_match
from tests.util.checker_test_case_with_args import DilleCheckerTestCase
from tests.util.regex_message_test import RegexMessageTest, assert_adds_messages, assert_not_adds_messages_with_pattern

HUGE_FOREST = "RFC-0017"


class TestHyperparameterMustBeLessThan(DilleCheckerTestCase):
    RUN_SAFE = False
    TARGET_RULES = [HUGE_FOREST]
