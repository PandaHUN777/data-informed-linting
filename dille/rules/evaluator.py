import logging
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from enum import Enum

import astroid.nodes as nodes

from dille.astroid_tools.kwargs.enriched_kwargs import EnrichedKwargs, build_enriched_kwargs_from_call
from dille.exceptions.safe import safe
from dille.rules.rule import Rule
from dille.base.checker_state import CheckerState
from dille.tracing.call_tracer import CallTracer
from dille.tracing.data_tracer import DataTracer
from dille.tracing.property_resolver import PropertyResolver

logger = logging.getLogger(__name__)


class RuleEvalState(Enum):
    """
    Represents the three possible states of a rule evaluation.
    Uses basic three-valued logic to aggregate multiple results.
    """

    Passed = 0
    Failed = 1
    Error = -1

    def __and__(self, other):
        if not isinstance(other, RuleEvalState):
            return NotImplemented
        # Any combination with ERROR returns ERROR
        if self == RuleEvalState.Error or other == RuleEvalState.Error:
            return RuleEvalState.Error
        # Standard boolean logic for PASSED/FAILED
        return (
            RuleEvalState.Passed if (self == RuleEvalState.Passed and other == RuleEvalState.Passed) else RuleEvalState.Failed
        )

    def __or__(self, other):
        if not isinstance(other, RuleEvalState):
            return NotImplemented
        # Any combination with ERROR returns ERROR
        if self == RuleEvalState.Error or other == RuleEvalState.Error:
            return RuleEvalState.Error
        # Standard boolean logic for PASSED/FAILED
        return RuleEvalState.Passed if (self == RuleEvalState.Passed or other == RuleEvalState.Passed) else RuleEvalState.Failed

    def __invert__(self):  # This handles the 'not' operation using the ~ operator
        if self == RuleEvalState.Error:
            return RuleEvalState.Error
        return RuleEvalState.Failed if self == RuleEvalState.Passed else RuleEvalState.Passed


@dataclass
class RuleEvaluationContext:
    state: CheckerState
    call_node: nodes.Call
    rule: Rule
    kwargs: EnrichedKwargs


class RuleEvaluator:
    def __init__(self, state: CheckerState):
        self._state = state

    def evaluate_rules_for_call(self, call_node: nodes.Call) -> Sequence[Rule]:
        """
        Identifies the rules for a call, evaluates them, and returns failures.
        """
        func_id = self._state.call_name_resolver.resolve(call_node)
        if func_id is None:
            return list()

        rules = self._state.rule_registry.for_endpoint(func_id)
        if len(rules) == 0:
            logger.warning(f"Could not find rules for function id '{func_id}'")
            func_id = self._state.call_name_resolver.resolve(call_node)
            return list()

        logger.info(f"Evaluating contract for '{func_id}'")
        failed_rules = [rule for rule in rules if self._evaluate_basic_rule(call_node, rule) == RuleEvalState.Failed]
        if len(failed_rules) > 0:
            str_rules = ", ".join(
                f"{rule.name} ({rule.id}{"; depricated" if rule.is_depricated else ""})" for rule in failed_rules
            )
            logger.info(f'Call to "{func_id}" violated {len(failed_rules)} rules: {str_rules}')
        return failed_rules

    def _evaluate_basic_rule(self, node: nodes.Call, rule: Rule) -> RuleEvalState:
        eval_method = rule.evaluator
        kwargs = build_enriched_kwargs_from_call(node, self._state)
        context = RuleEvaluationContext(self._state, node, rule, kwargs)
        state = self._run_eval_method(eval_method, context)
        if state is None:
            state = RuleEvalState.Error
        return state

    @safe
    def _run_eval_method(self, eval_method: Callable, context: RuleEvaluationContext) -> RuleEvalState:
        passed = eval_method(context)
        state = RuleEvalState.Passed if passed else RuleEvalState.Failed
        return state
