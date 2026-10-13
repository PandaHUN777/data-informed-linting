"""Class which test ChainIndexingPandasChecker."""

import inspect
from typing import get_type_hints

from dille.util.dicts.safe_dict import SafeDict
from dille.rules.evaluator import RuleEvaluationContext
from dille.rules.rule_registry import RuleRegistry


class TestRuleLoader:
    """Class which test ChainIndexingPandasChecker."""

    def setup_method(self):
        self._registry = RuleRegistry()
        self._registry.discover_package()

    def test_load_rules(self):
        """Test if the ruleset is loaded correctly."""

        contracts = self._registry._rules
        assert len(contracts) > 0, "The number of contracts must be greater than 0"

    def test_unique_ids(self):
        known = set()
        duplicate = SafeDict(default_value=list)
        for id, rule in self._registry._rules.items():
            if id in known:
                duplicate[id].append(rule)
            known.add(id)
        assert len(duplicate) == 0, f'Found {len(duplicate)} duplicate IDs'

    def test_rule_evaluator_endpoints(self):
        for id_, rule in self._registry._rules.items():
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
        no_deprecated = self._registry.select(exclude_tags=['deprecated'])
        assert not any(
            'deprecated' in rule.tags for rule in no_deprecated
        ), "A depricated rule was loaded while load_depricated is set to False"
