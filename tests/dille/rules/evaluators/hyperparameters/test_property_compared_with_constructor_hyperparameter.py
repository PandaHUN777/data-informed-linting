from unittest.mock import patch

from dille.tracing.property_resolver import PropertyResolver
from tests.resources.resource_management import load_data_based_script
from tests.util.ast_node_finder import find_node, string_match
from tests.util.checker_test_case_with_args import DilleCheckerTestCase
from tests.util.regex_message_test import (
    RegexMessageTest,
    assert_adds_messages,
    assert_not_adds_messages_with_pattern,
)

PROPERTY_COMPARISON_RULE_ID = "KNC-0108"


class TestPropertyComparedWithConstructorHyperparameter(DilleCheckerTestCase):
    RUN_SAFE = False
    TARGET_RULES = [PROPERTY_COMPARISON_RULE_ID]

    def test_reports_neighbor_count_larger_than_training_sample_count(self) -> None:
        script = load_data_based_script("simple_rf", ["numeric_uniform_dataset", "binary_labels"])
        script = script.replace(
            "sklearn.ensemble.RandomForestClassifier(random_state=42, max_samples=0.6)",
            "sklearn.neighbors.KNeighborsClassifier(n_neighbors=100)",
        )
        script = script.replace("import sklearn.ensemble", "import sklearn.ensemble\nimport sklearn.neighbors")
        script = script.replace("rf.fit", "model.fit").replace("rf =", "model =")

        with patch.object(PropertyResolver, "get_properties", return_value=10):
            ast = self.walk_script(script)
        fit = find_node(ast.body, string_match("model.fit"))

        assert_adds_messages(self, RegexMessageTest.from_node(PROPERTY_COMPARISON_RULE_ID, fit.value))

    def test_allows_neighbor_count_at_most_training_sample_count(self) -> None:
        script = load_data_based_script("simple_rf", ["numeric_uniform_dataset", "binary_labels"])
        script = script.replace(
            "sklearn.ensemble.RandomForestClassifier(random_state=42, max_samples=0.6)",
            "sklearn.neighbors.KNeighborsClassifier(n_neighbors=10)",
        )
        script = script.replace("import sklearn.ensemble", "import sklearn.ensemble\nimport sklearn.neighbors")
        script = script.replace("rf.fit", "model.fit").replace("rf =", "model =")

        with patch.object(PropertyResolver, "get_properties", return_value=10):
            self.walk_script(script)

        assert_not_adds_messages_with_pattern(self, PROPERTY_COMPARISON_RULE_ID)
