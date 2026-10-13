import logging
from collections.abc import Callable, Sequence, Iterable
from dataclasses import dataclass
from enum import Enum

import astroid.nodes as nodes

from dille.util.dicts.safe_dict import SafeDict
from dille.dastroid.call_name_resolver import CallNameResolver
from dille.dastroid.kwargs.enriched_kwargs import EnrichedKwargs, build_enriched_kwargs_from_call
from dille.definitions.prerequisites.evaluate import PrerequisiteEvaluator
from dille.exceptions.safe import safe
from dille.rules.rule_registry import Rule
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
    property_resolver: PropertyResolver
    call_node: nodes.Call
    call_tracer: CallTracer
    data_tracer: DataTracer
    rule: Rule
    kwargs: EnrichedKwargs


class RuleEvaluator:
    def __init__(
        self,
        data_tracer: DataTracer,
        call_tracer: CallTracer,
        property_helper: PropertyResolver,
        rules: Iterable[Rule],
        is_allowed_rule: Callable[[Rule], bool],
    ):
        self._data_tracer = data_tracer
        self._call_tracer = call_tracer
        self._property_helper = property_helper
        self._rules = _map_rules_per_endpoint(rules)
        self._prerequisite_evaluator = PrerequisiteEvaluator(self._data_tracer, self._call_tracer)
        self._name_resolver = CallNameResolver(self._data_tracer)
        self._is_allowed_rule = is_allowed_rule

    def evaluate_rules_for_call(self, call_node: nodes.Call) -> Sequence[Rule]:
        """
        Identifies what rule(s) should be evaluated, tests their prerequisites,
        and performs the evaluation, returning its results.
        """
        func_id = self._name_resolver.resolve(call_node)
        if func_id is None:
            return list()

        if func_id not in self._rules:
            logger.warning(f"Could not find rules for function id '{func_id}'")
            func_id = self._name_resolver.resolve(call_node)
            return list()

        logger.info(f"Evaluating contract for '{func_id}'")
        rules = self._rules[func_id]
        rules = [rule for rule in rules if self._is_allowed_rule(rule)]
        failed_rules = [rule for rule in rules if self._evaluate_basic_rule(call_node, rule) == RuleEvalState.Failed]
        if len(failed_rules) > 0:
            str_rules = ", ".join(
                f"{rule.id} ({rule.id}{"; depricated" if rule.is_depricated else ""})" for rule in failed_rules
            )
            logger.info(f'Call to "{func_id}" violated {len(failed_rules)} rules: {str_rules}')
        return failed_rules

    def _evaluate_basic_rule(self, node: nodes.Call, rule: Rule) -> RuleEvalState:
        eval_method = rule.evaluator
        kwargs = build_enriched_kwargs_from_call(node, self._data_tracer)
        context = RuleEvaluationContext(self._property_helper, node, self._call_tracer, self._data_tracer, rule, kwargs)
        state = self._run_eval_method(eval_method, context)
        if state is None:
            state = RuleEvalState.Error
        return state

    @safe
    def _run_eval_method(self, eval_method: Callable, context: RuleEvaluationContext) -> RuleEvalState:
        passed = eval_method(context)
        state = RuleEvalState.Passed if passed else RuleEvalState.Failed
        return state


def _map_rules_per_endpoint(rules: Iterable[Rule]) -> dict[str, list[Rule]]:
    mapping: SafeDict[str, list[Rule]] = SafeDict(default_value=list)
    for rule in rules:
        mapping[rule.api_endpoint].append(rule)
    return dict(mapping)
