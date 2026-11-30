"""Rules for sklearn.preprocessing.StandardScaler."""

from dille.rules.decorators import multi_rule, rule
from dille.rules.evaluator import RuleEvaluationContext
from dille.rules.evaluators.data_.column_order import preserve_column_order
from dille.rules.evaluators.data_.data import (
    input_must_be_matrix,
    is_normally_distributed,
    is_numeric_data,
    mean_and_variance_are_similar,
    no_missing_data,
)

_CONSTRUCTOR = "sklearn.preprocessing.StandardScaler"
_FIT_METHODS = [f"{_CONSTRUCTOR}.fit", f"{_CONSTRUCTOR}.fit_transform"]


@rule(rule_id="SS-0001", api_endpoint=_CONSTRUCTOR, tags=["deprecated", "hyperparameter"])
def scaling_is_enabled(context: RuleEvaluationContext) -> bool:
    """At least one of centering or scaling must be enabled."""
    kwargs = context.state.node_kwarg_resolver.get(context.call_node)
    with_mean = kwargs.get_const(keyword="with_mean")
    with_std = kwargs.get_const(keyword="with_std")
    result = not (with_mean is False and with_std is False)
    return result


@multi_rule(
    rule_id="SS-0101",
    api=_CONSTRUCTOR,
    endpoints=["fit", "partial_fit", "fit_transform"],
    tags=["deprecated", "data"],
)
def input_is_numeric(context: RuleEvaluationContext) -> bool:
    """StandardScaler requires numeric input."""
    return is_numeric_data(data_parameter="X", context=context)


@multi_rule(
    rule_id="SS-0102",
    api=_CONSTRUCTOR,
    endpoints=["fit", "partial_fit", "fit_transform"],
    tags=["deprecated", "data"],
)
def input_has_no_missing_values(context: RuleEvaluationContext) -> bool:
    """Input data must not contain missing values."""
    return no_missing_data(data_parameter="X", context=context)


@multi_rule(
    rule_id="SS-0103",
    api=_CONSTRUCTOR,
    endpoints=["fit", "partial_fit", "fit_transform"],
    tags=["deprecated", "data"],
)
def input_is_a_matrix(context: RuleEvaluationContext) -> bool:
    """Scaler input must be two-dimensional."""
    return input_must_be_matrix(context, "X")


@multi_rule(
    rule_id="SS-0104",
    api=_CONSTRUCTOR,
    endpoints=["fit", "partial_fit", "fit_transform", "transform"],
    tags=["deprecated", "data"],
)
def input_is_approximately_normal(context: RuleEvaluationContext) -> bool:
    """The input features should be approximately normally distributed."""
    return is_normally_distributed(data_parameter="X", context=context, max_p_value=0.05)


@rule(rule_id="SS-0201", api_endpoint=f"{_CONSTRUCTOR}.transform", tags=["deprecated", "structural"])
def preserve_fitted_column_order(context: RuleEvaluationContext) -> bool:
    """Transform data must preserve the feature order used during fitting."""
    return preserve_column_order(context, target="X", other_methods=_FIT_METHODS, other_target="X")


@rule(rule_id="SS-0202", api_endpoint=f"{_CONSTRUCTOR}.transform", tags=["deprecated", "structural", "data"])
def fitted_and_transform_distributions_are_similar(context: RuleEvaluationContext) -> bool:
    """The transform data distribution should be similar to the fitted distribution."""
    return mean_and_variance_are_similar(context, target="X", other_methods=_FIT_METHODS, other_target="X", min_p_value=0.05)
