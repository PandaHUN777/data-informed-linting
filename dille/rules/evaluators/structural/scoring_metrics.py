"""Reusable scoring-metric compatibility checks."""

import logging
from collections.abc import Collection
from dataclasses import dataclass

import astroid.nodes as nodes

from dille.astroid_tools.types import AstroidName
from dille.extract_pipeline.pipeline_extracter import build_pipeline_trace
from dille.rules.evaluator import RuleEvaluationContext
from dille.rules.evaluators.sklearn_endpoint_sets import (
    ALL_EVALUATION_METRIC_FUNCTIONS,
    ALL_SCORING_FUNCTIONS,
    CLASSIFICATION_METRIC_FUNCTIONS,
    CLASSIFICATION_SCORING_FUNCTIONS,
    REGRESSION_METRIC_FUNCTIONS,
    REGRESSION_SCORING_FUNCTIONS,
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class InvalidScoringConfig:
    valid_metric_functions: Collection[str]
    valid_scoring_functions: Collection[str]
    known_metric_functions: Collection[str]
    known_scoring_functions: Collection[str]


SKLEARN_CLASSIFICATION_SCORING_CONFIG = InvalidScoringConfig(
    valid_metric_functions=CLASSIFICATION_METRIC_FUNCTIONS,
    valid_scoring_functions=CLASSIFICATION_SCORING_FUNCTIONS,
    known_metric_functions=ALL_EVALUATION_METRIC_FUNCTIONS,
    known_scoring_functions=ALL_SCORING_FUNCTIONS,
)
SKLEARN_REGRESSION_SCORING_CONFIG = InvalidScoringConfig(
    valid_metric_functions=REGRESSION_METRIC_FUNCTIONS,
    valid_scoring_functions=REGRESSION_SCORING_FUNCTIONS,
    known_metric_functions=ALL_EVALUATION_METRIC_FUNCTIONS,
    known_scoring_functions=ALL_SCORING_FUNCTIONS,
)


class InvalidScoringEvaluator:
    def __init__(self, config: InvalidScoringConfig, predictor_constructors: Collection[str]):
        self._config = config
        self._predictor_constructors = predictor_constructors

    def evaluate(self, context: RuleEvaluationContext) -> bool:
        kwargs = context.state.node_kwarg_resolver.get(context.call_node)
        if kwargs.is_default_kwarg(keyword="scoring"):
            result = True  # sklearn's default estimator score is task-compatible.
            return result
        estimator = _get_context_argument(context, "estimator")
        if not isinstance(estimator, nodes.NodeNG):
            logger.warning("Could not find estimator used in scoring metric.")
            result = True  # The estimator argument is not statically traceable.
            return result
        predictor = self._predictor_constructor_from_value(estimator, context)
        if predictor is None:
            result = True  # The estimator does not trace to a configured predictor.
            return result
        scoring = _get_context_argument(context, "scoring")
        if scoring is None:
            result = True  # The scoring value is not statically traceable.
            return result
        result = self._scoring_value_is_valid(scoring, context)
        return result

    def _predictor_constructor_from_value(self, value: nodes.NodeNG, context: RuleEvaluationContext) -> str | None:
        source = _resolve_assigned_value(value, context)
        if source is None:
            constructor = None
            return constructor
        if isinstance(source, nodes.Call):
            source_name = context.state.call_name_resolver.resolve(source)
            if source_name is not None:
                for constructor in self._predictor_constructors:
                    if source_name == constructor or source_name.startswith(f"{constructor}."):
                        return constructor
        pipeline = build_pipeline_trace(source, context.state, raise_on_exception=False)
        found_constructors: set[str] = set()
        pending = [pipeline]
        seen: set[int] = set()
        while pending:
            current = pending.pop()
            if id(current) in seen:
                continue
            seen.add(id(current))
            if isinstance(current.ast_node, nodes.Call):
                call_name = context.state.call_name_resolver.resolve(current.ast_node)
                if call_name is not None:
                    for constructor in self._predictor_constructors:
                        if call_name == constructor or call_name.startswith(f"{constructor}."):
                            found_constructors.add(constructor)
            pending.extend(current.parents)

        if len(found_constructors) != 1:
            logger.warning(f"Found {len(found_constructors)} constructors, while expecting only 1.")
            return None
        constructor = found_constructors.pop()
        return constructor

    def _scoring_value_is_valid(self, value: nodes.NodeNG, context: RuleEvaluationContext) -> bool:
        if isinstance(value, nodes.Const) and isinstance(value.value, str):
            if value.value not in self._config.known_scoring_functions:
                is_valid = True  # This is not a recognized sklearn scorer string.
                return is_valid
            is_valid = value.value in self._config.valid_scoring_functions
            return is_valid

        if isinstance(value, AstroidName):
            assigned_value = _resolve_assigned_value(value, context)
            if assigned_value is None:
                is_valid = True  # The scoring variable has no statically resolvable assignment.
                return is_valid
            if assigned_value is not value:
                is_valid = self._scoring_value_is_valid(assigned_value, context)
                return is_valid
            is_valid = True  # The scoring variable does not resolve to a known scorer.
            return is_valid

        if isinstance(value, (nodes.List, nodes.Tuple, nodes.Set)):
            all_valid = all(self._scoring_value_is_valid(element, context) for element in value.elts)
            return all_valid

        if isinstance(value, nodes.Dict):
            all_valid = all(self._scoring_value_is_valid(scorer, context) for _, scorer in value.items)
            return all_valid

        if isinstance(value, nodes.Call):
            scorer_name = context.state.call_name_resolver.resolve(value)
            if scorer_name != "sklearn.metrics.make_scorer":
                is_valid = True  # Unknown scorer factories are outside the supported check.
                return is_valid
            scorer_kwargs = context.state.node_kwarg_resolver.get(value, set_defaults=False)
            metric = scorer_kwargs.get(keyword="score_func")
            metric_name = _dotted_name(metric) if isinstance(metric, nodes.NodeNG) else None
            if metric_name is None:
                is_valid = True  # The scorer's metric function is not statically resolvable.
                return is_valid
            function_name = metric_name.rsplit(".", 1)[-1]
            if function_name not in self._config.known_metric_functions:
                is_valid = True  # The scorer wraps a metric outside this sklearn metric catalog.
                return is_valid
            is_valid = function_name in self._config.valid_metric_functions
            return is_valid

        if isinstance(value, (nodes.Name, nodes.Attribute)):
            metric_name = _dotted_name(value)
            if metric_name is not None:
                function_name = metric_name.rsplit(".", 1)[-1]
                if function_name in self._config.known_metric_functions:
                    is_valid = function_name in self._config.valid_metric_functions
                    return is_valid
            is_valid = True  # Callable scorer values outside the known metrics are left unchanged.
            return is_valid

        is_valid = True  # Dynamic scoring expressions cannot be classified statically.
        return is_valid


def no_invalid_scoring_metric(
    context: RuleEvaluationContext, *, config: InvalidScoringConfig, predictor_constructors: Collection[str]
) -> bool:
    """Check model-selection scoring against the configured predictor task."""
    evaluator = InvalidScoringEvaluator(config, predictor_constructors)
    result = evaluator.evaluate(context)
    return result


def _get_context_argument(context: RuleEvaluationContext, argument_name: str) -> nodes.NodeNG | None:
    try:
        kwargs = context.state.node_kwarg_resolver.get(context.call_node)
        argument = kwargs.get(keyword=argument_name)
    except KeyError:
        argument = None
        return argument
    argument = argument if isinstance(argument, nodes.NodeNG) else None
    return argument


def _resolve_assigned_value(value: nodes.NodeNG, context: RuleEvaluationContext) -> nodes.NodeNG | None:
    if not isinstance(value, AstroidName):
        return value
    key = context.state.data_tracer.get_singular_key(value)
    if not context.state.data_tracer.trace_exists(key):
        value_node = None
        return value_node
    value_node = context.state.data_tracer.resolve_to_assigned_value_node(value)
    return value_node


def _dotted_name(value: nodes.NodeNG) -> str | None:
    parts: list[str] = []
    current = value
    while isinstance(current, nodes.Attribute):
        parts.append(current.attrname)
        current = current.expr
    if not isinstance(current, nodes.Name):
        name = None
        return name
    parts.append(current.name)
    name = ".".join(reversed(parts))
    return name
