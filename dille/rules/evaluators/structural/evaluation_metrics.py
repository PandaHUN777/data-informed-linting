"""Reusable sklearn evaluation-metric compatibility checks."""

import logging
from collections.abc import Collection

import astroid.nodes as nodes

from dille.astroid_tools.kwargs.enriched_kwargs import build_enriched_kwargs_from_call
from dille.astroid_tools.types import AstroidName
from dille.extract_pipeline.pipeline_extracter import build_pipeline_trace
from dille.rules.evaluator import RuleEvaluationContext

logger = logging.getLogger(__name__)

CLASSIFICATION_METRIC_FUNCTIONS = {
    "accuracy_score",
    "adjusted_mutual_info_score",
    "adjusted_rand_score",
    "average_precision_score",
    "balanced_accuracy_score",
    "brier_score_loss",
    "completeness_score",
    "f1_score",
    "fowlkes_mallows_score",
    "hamming_loss",
    "hinge_loss",
    "homogeneity_score",
    "jaccard_score",
    "log_loss",
    "matthews_corrcoef",
    "mutual_info_score",
    "normalized_mutual_info_score",
    "precision_score",
    "rand_score",
    "recall_score",
    "roc_auc_score",
    "top_k_accuracy_score",
    "v_measure_score",
    "zero_one_loss",
}

REGRESSION_METRIC_FUNCTIONS = {
    "d2_absolute_error_score",
    "d2_pinball_score",
    "d2_tweedie_score",
    "explained_variance_score",
    "max_error",
    "mean_absolute_error",
    "mean_absolute_percentage_error",
    "mean_gamma_deviance",
    "mean_pinball_loss",
    "mean_poisson_deviance",
    "mean_squared_error",
    "mean_squared_log_error",
    "median_absolute_error",
    "r2_score",
    "root_mean_squared_error",
    "root_mean_squared_log_error",
}

CLASSIFICATION_SCORING_FUNCTIONS = {
    "accuracy",
    "adjusted_mutual_info_score",
    "adjusted_rand_score",
    "average_precision",
    "balanced_accuracy",
    "completeness_score",
    "f1",
    "f1_macro",
    "f1_micro",
    "f1_samples",
    "f1_weighted",
    "fowlkes_mallows_score",
    "homogeneity_score",
    "jaccard",
    "jaccard_macro",
    "jaccard_micro",
    "jaccard_samples",
    "jaccard_weighted",
    "matthews_corrcoef",
    "mutual_info_score",
    "neg_brier_score",
    "neg_log_loss",
    "neg_negative_likelihood_ratio",
    "normalized_mutual_info_score",
    "positive_likelihood_ratio",
    "precision",
    "precision_macro",
    "precision_micro",
    "precision_samples",
    "precision_weighted",
    "rand_score",
    "recall",
    "recall_macro",
    "recall_micro",
    "recall_samples",
    "recall_weighted",
    "roc_auc",
    "roc_auc_ovo",
    "roc_auc_ovo_weighted",
    "roc_auc_ovr",
    "roc_auc_ovr_weighted",
    "top_k_accuracy",
    "v_measure_score",
}

REGRESSION_SCORING_FUNCTIONS = {
    "d2_absolute_error_score",
    "explained_variance",
    "neg_max_error",
    "neg_mean_absolute_error",
    "neg_mean_absolute_percentage_error",
    "neg_mean_gamma_deviance",
    "neg_mean_poisson_deviance",
    "neg_mean_squared_error",
    "neg_mean_squared_log_error",
    "neg_median_absolute_error",
    "neg_root_mean_squared_error",
    "neg_root_mean_squared_log_error",
    "r2",
}

ALL_EVALUATION_METRIC_FUNCTIONS = CLASSIFICATION_METRIC_FUNCTIONS | REGRESSION_METRIC_FUNCTIONS
ALL_SCORING_FUNCTIONS = CLASSIFICATION_SCORING_FUNCTIONS | REGRESSION_SCORING_FUNCTIONS


def no_invalid_classification_evaluation_metric(
    context: RuleEvaluationContext,
    *,
    predictor_constructors: Collection[str],
) -> bool:
    """Check a metric call against classification predictions and its allowed metrics."""
    return _no_invalid_evaluation_metric(
        context,
        predictor_constructors=predictor_constructors,
        valid_metric_functions=CLASSIFICATION_METRIC_FUNCTIONS,
    )


def no_invalid_regression_evaluation_metric(
    context: RuleEvaluationContext,
    *,
    predictor_constructors: Collection[str],
) -> bool:
    """Check a metric call against regression predictions and its allowed metrics."""
    return _no_invalid_evaluation_metric(
        context,
        predictor_constructors=predictor_constructors,
        valid_metric_functions=REGRESSION_METRIC_FUNCTIONS,
    )


def no_invalid_classification_scoring_metric(
    context: RuleEvaluationContext,
    *,
    predictor_constructors: Collection[str],
) -> bool:
    """Check model-selection scoring for the supplied classification estimators."""
    return no_invalid_scoring_metric(
        context,
        predictor_constructors=predictor_constructors,
        valid_metric_functions=CLASSIFICATION_METRIC_FUNCTIONS,
        valid_scoring_functions=CLASSIFICATION_SCORING_FUNCTIONS,
        known_metric_functions=ALL_EVALUATION_METRIC_FUNCTIONS,
        known_scoring_functions=ALL_SCORING_FUNCTIONS,
    )


def no_invalid_regression_scoring_metric(
    context: RuleEvaluationContext,
    *,
    predictor_constructors: Collection[str],
) -> bool:
    """Check model-selection scoring for the supplied regression estimators."""
    return no_invalid_scoring_metric(
        context,
        predictor_constructors=predictor_constructors,
        valid_metric_functions=REGRESSION_METRIC_FUNCTIONS,
        valid_scoring_functions=REGRESSION_SCORING_FUNCTIONS,
        known_metric_functions=ALL_EVALUATION_METRIC_FUNCTIONS,
        known_scoring_functions=ALL_SCORING_FUNCTIONS,
    )


def _no_invalid_evaluation_metric(
    context: RuleEvaluationContext,
    *,
    predictor_constructors: Collection[str],
    valid_metric_functions: Collection[str],
) -> bool:
    prediction = _prediction_argument(context)
    if prediction is None:
        result = True  # The metric call has no traceable prediction argument.
        return result
    predictor = _predictor_constructor_from_value(
        prediction,
        context,
        predictor_constructors=predictor_constructors,
    )
    if predictor is None:
        result = True  # The predictions do not trace to a configured predictor.
        return result
    metric_name = context.state.call_name_resolver.resolve(context.call_node)
    function_name = metric_name.rsplit(".", 1)[-1] if metric_name else ""
    if function_name in valid_metric_functions:
        result = True  # The metric is explicitly compatible with this predictor task.
        return result
    result = False  # A recognized metric not on the allowed list evaluates this task.
    return result


def no_invalid_scoring_metric(
    context: RuleEvaluationContext,
    *,
    predictor_constructors: Collection[str],
    valid_metric_functions: Collection[str],
    valid_scoring_functions: Collection[str],
    known_metric_functions: Collection[str],
    known_scoring_functions: Collection[str],
) -> bool:
    kwargs = context.kwargs
    if kwargs.is_default_kwarg("scoring"):
        result = True  # sklearn's default estimator score is task-compatible.
        return result
    estimator = _get_context_argument(context, "estimator")
    if not isinstance(estimator, nodes.NodeNG):
        logger.warning("Could not find estimator used in scoring metric.")
        result = True  # The estimator argument is not statically traceable.
        return result
    predictor = _predictor_constructor_from_value(
        estimator,
        context,
        predictor_constructors=predictor_constructors,
    )
    if predictor is None:
        result = True  # The estimator does not trace to a configured predictor.
        return result
    scoring = _get_context_argument(context, "scoring")
    if scoring is None:
        result = True  # The scoring value is not statically traceable.
        return result
    result = _scoring_value_is_valid(
        scoring,
        context,
        valid_metric_functions=valid_metric_functions,
        valid_scoring_functions=valid_scoring_functions,
        known_metric_functions=known_metric_functions,
        known_scoring_functions=known_scoring_functions,
    )
    return result


def _predictor_constructor_from_value(
    value: nodes.NodeNG,
    context: RuleEvaluationContext,
    *,
    predictor_constructors: Collection[str],
) -> str | None:
    source = _resolve_assigned_value(value, context)
    if source is None:
        constructor = None
        return constructor
    if isinstance(source, nodes.Call):
        source_name = context.state.call_name_resolver.resolve(source)
        if source_name is not None:
            for constructor in predictor_constructors:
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
                for constructor in predictor_constructors:
                    if call_name == constructor or call_name.startswith(f"{constructor}."):
                        found_constructors.add(constructor)
        pending.extend(current.parents)

    if len(found_constructors) != 1:
        # If we don't find a constructor, or when we find multiple, we return None,
        # as it's unclear which one to pick.
        logger.warning(f"Found {len(found_constructors)} constructors, while expecting only 1.")
        return None
    constructor = found_constructors.pop()
    return constructor


def _prediction_argument(context: RuleEvaluationContext) -> nodes.NodeNG | None:
    for argument_name in ("y_pred", "y_score", "y_proba", "labels_pred", "pred_decision"):
        if context.kwargs.has(argument_name):
            prediction = _get_context_argument(context, argument_name)
            if isinstance(prediction, nodes.NodeNG):
                return prediction
    prediction = None
    return prediction


def _get_context_argument(context: RuleEvaluationContext, argument_name: str) -> nodes.NodeNG | None:
    try:
        argument = context.kwargs.get(argument_name)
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


def _scoring_value_is_valid(
    value: nodes.NodeNG,
    context: RuleEvaluationContext,
    *,
    valid_metric_functions: Collection[str],
    valid_scoring_functions: Collection[str],
    known_metric_functions: Collection[str],
    known_scoring_functions: Collection[str],
) -> bool:
    if isinstance(value, nodes.Const) and isinstance(value.value, str):
        if value.value not in known_scoring_functions:
            is_valid = True  # This is not a recognized sklearn scorer string.
            return is_valid
        is_valid = value.value in valid_scoring_functions
        return is_valid

    if isinstance(value, AstroidName):
        assigned_value = _resolve_assigned_value(value, context)
        if assigned_value is None:
            is_valid = True  # The scoring variable has no statically resolvable assignment.
            return is_valid
        if assigned_value is not value:
            is_valid = _scoring_value_is_valid(
                assigned_value,
                context,
                valid_metric_functions=valid_metric_functions,
                valid_scoring_functions=valid_scoring_functions,
                known_metric_functions=known_metric_functions,
                known_scoring_functions=known_scoring_functions,
            )
            return is_valid
        is_valid = True  # The scoring variable does not resolve to a known scorer.
        return is_valid

    if isinstance(value, (nodes.List, nodes.Tuple, nodes.Set)):
        all_valid = all(
            _scoring_value_is_valid(
                element,
                context,
                valid_metric_functions=valid_metric_functions,
                valid_scoring_functions=valid_scoring_functions,
                known_metric_functions=known_metric_functions,
                known_scoring_functions=known_scoring_functions,
            )
            for element in value.elts
        )
        return all_valid

    if isinstance(value, nodes.Dict):
        all_valid = all(
            _scoring_value_is_valid(
                scorer,
                context,
                valid_metric_functions=valid_metric_functions,
                valid_scoring_functions=valid_scoring_functions,
                known_metric_functions=known_metric_functions,
                known_scoring_functions=known_scoring_functions,
            )
            for _, scorer in value.items
        )
        return all_valid

    if isinstance(value, nodes.Call):
        scorer_name = context.state.call_name_resolver.resolve(value)
        if scorer_name != "sklearn.metrics.make_scorer":
            is_valid = True  # Unknown scorer factories are outside the supported check.
            return is_valid
        scorer_kwargs = build_enriched_kwargs_from_call(value, context.state, set_defaults=False)
        metric = scorer_kwargs.get("score_func")
        metric_name = _dotted_name(metric) if isinstance(metric, nodes.NodeNG) else None
        if metric_name is None:
            is_valid = True  # The scorer's metric function is not statically resolvable.
            return is_valid
        function_name = metric_name.rsplit(".", 1)[-1]
        if function_name not in known_metric_functions:
            is_valid = True  # The scorer wraps a metric outside this sklearn metric catalog.
            return is_valid
        is_valid = function_name in valid_metric_functions
        return is_valid

    if isinstance(value, (nodes.Name, nodes.Attribute)):
        metric_name = _dotted_name(value)
        if metric_name is not None:
            function_name = metric_name.rsplit(".", 1)[-1]
            if function_name in known_metric_functions:
                is_valid = function_name in valid_metric_functions
                return is_valid
        is_valid = True  # Callable scorer values outside the known metrics are left unchanged.
        return is_valid

    is_valid = True  # Dynamic scoring expressions cannot be classified statically.
    return is_valid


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
