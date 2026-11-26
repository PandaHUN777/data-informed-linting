"""Reusable evaluation-metric compatibility checks."""

import logging
from collections.abc import Collection, Mapping
from dataclasses import dataclass

import astroid.nodes as nodes

from dille.astroid_tools.types import AstroidName
from dille.extract_pipeline.pipeline_extracter import build_pipeline_trace
from dille.rules.evaluator import RuleEvaluationContext
from dille.rules.evaluators.sklearn_endpoint_sets import (
    ALL_EVALUATION_METRIC_FUNCTIONS,
    CLASSIFICATION_METRIC_FUNCTIONS,
    REGRESSION_METRIC_FUNCTIONS,
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class InvalidMetricConfig:
    valid_metric_functions: Collection[str]
    # Maps each metric function that the rule evaluates to the parameter that receives the predictions.
    prediction_arguments: Mapping[str, str]


SKLEARN_CLASSIFICATION_METRIC_CONFIG = InvalidMetricConfig(
    valid_metric_functions=CLASSIFICATION_METRIC_FUNCTIONS, prediction_arguments=ALL_EVALUATION_METRIC_FUNCTIONS
)
SKLEARN_REGRESSION_METRIC_CONFIG = InvalidMetricConfig(
    valid_metric_functions=REGRESSION_METRIC_FUNCTIONS, prediction_arguments=ALL_EVALUATION_METRIC_FUNCTIONS
)


class InvalidMetricEvaluator:
    def __init__(self, config: InvalidMetricConfig, predictor_constructors: Collection[str]):
        self._config = config
        self._predictor_constructors = predictor_constructors

    def evaluate(self, context: RuleEvaluationContext) -> bool:
        return self._no_invalid_evaluation_metric(context)

    def _no_invalid_evaluation_metric(self, context: RuleEvaluationContext) -> bool:
        metric_name = context.state.call_name_resolver.resolve(context.call_node)
        if metric_name is None:
            raise ValueError(f"Could not resolve the metric call {context.call_node.as_string()}.")
        function_name = metric_name.rsplit(".", 1)[-1]
        prediction = _prediction_argument(context, self._config.prediction_arguments[function_name])
        if prediction is None:
            result = True  # The metric call has no traceable prediction argument.
            return result
        predictor = self._predictor_constructor_from_value(prediction, context)
        if predictor is None:
            result = True  # The predictions do not trace to a configured predictor.
            return result
        if function_name in self._config.valid_metric_functions:
            result = True  # The metric is explicitly compatible with this predictor task.
            return result
        result = False  # A recognized metric not on the allowed list evaluates this task.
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


def no_invalid_evaluation_metrics(
    context: RuleEvaluationContext, *, config: InvalidMetricConfig, predictor_constructors: Collection[str]
) -> bool:
    """Check a metric call against the configured predictor task."""
    evaluator = InvalidMetricEvaluator(config, predictor_constructors)
    result = evaluator.evaluate(context)
    return result


def _prediction_argument(context: RuleEvaluationContext, argument_name: str) -> nodes.NodeNG | None:
    kwargs = context.state.node_kwarg_resolver.get(context.call_node)
    if not kwargs.has(keyword=argument_name):
        prediction = None  # The call does not pass the prediction parameter.
        return prediction
    prediction = _get_context_argument(context, argument_name)
    return prediction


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
