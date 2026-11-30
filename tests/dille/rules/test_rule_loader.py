"""Class which test ChainIndexingPandasChecker."""

import inspect
import itertools
from typing import get_type_hints

from dille.rules.evaluator import RuleEvaluationContext
from dille.rules.rule_registry import RuleRegistry
from dille.util.dicts.safe_dict import SafeDict


class TestRuleLoader:
    """Class which test ChainIndexingPandasChecker."""

    def setup_method(self):
        self._registry = RuleRegistry()
        self._registry.discover_package()

    def test_load_rules(self):
        """Test if the ruleset is loaded correctly."""

        contracts = self._registry.all()
        assert len(contracts) > 0, "The number of contracts must be greater than 0"

    def test_unique_ids(self):
        known = set()
        duplicate = SafeDict(default_value=list)
        for rule in self._registry.all():
            if rule.id in known:
                duplicate[rule.id].append(rule)
            known.add(rule.id)
        assert len(duplicate) == 0, f"Found {len(duplicate)} duplicate IDs"

    def test_rule_evaluator_endpoints(self):
        for id_, rule in self._registry._registry.items():
            # Input parameter
            sig = inspect.signature(rule.evaluator)
            params = list(sig.parameters.values())
            assert len(params) == 1, "You can only have one parameter for an evaluation function."
            param = params[0].name
            hints = get_type_hints(rule.evaluator)
            param_type = hints[param]
            assert param_type is RuleEvaluationContext, "Input parameter must be `RuleEvaluationContext`"

            # Return type
            assert "return" in hints, f"Evaluator {rule.id} does not specify its return type."
            return_type = hints["return"]
            assert return_type is bool, "Return type must be bool"

    def test_no_depricated_loaded(self):
        no_deprecated = self._registry.select(exclude_tags=["deprecated"])
        assert not any(
            "deprecated" in rule.tags for rule in no_deprecated
        ), "A depricated rule was loaded while load_depricated is set to False"

    def test_select_include_prefixes(self):
        all_rules = self._registry.all()
        tag = "RFC"
        prefix_subset = self._registry.select(include_prefixes=[tag])
        assert len(prefix_subset) > 0, f"include_prefixes with {tag=} returned an empty list"
        assert len(all_rules) > len(prefix_subset), "include_prefixes did not reduce the number of rules"

    def test_select_include_tags(self):
        all_rules = self._registry.all()
        tested_tags = ["hyperparameter", "data", "structural"]
        rule_ids: list[set[str]] = list()
        for tag in tested_tags:
            tag_subset = self._registry.select(include_tags=[tag])
            assert len(tag_subset) > 0, f"include_tags with {tag=} returned an empty list"
            assert len(all_rules) > len(tag_subset), f"include_tags with {tag=} did not reduce the number of rules"
            rule_ids.append(set(ele.id for ele in tag_subset))
        for ids_a, ids_b in itertools.combinations(rule_ids, r=2):
            difference = ids_a.difference(ids_b)
            assert len(difference) > 0, "include_tags did not return different sets when using different tags."

    def test_select_exclude_tags(self):
        all_rules = self._registry.all()
        tested_tags = ["hyperparameter", "data", "structural"]
        rule_ids: list[set[str]] = list()
        for tag in tested_tags:
            tag_subset = self._registry.select(exclude_tags=[tag])
            assert len(tag_subset) > 0, f"exclude_tags with {tag=} returned an empty list"
            assert len(all_rules) > len(tag_subset), f"exclude_tags with {tag=} did not reduce the number of rules"
            rule_ids.append(set(ele.id for ele in tag_subset))
        for ids_a, ids_b in itertools.combinations(rule_ids, r=2):
            difference = ids_a.difference(ids_b)
            assert len(difference) > 0, "exclude_tags did not return different sets when using different tags."
