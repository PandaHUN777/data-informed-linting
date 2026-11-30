"""Rules for sklearn.preprocessing.MinMaxScaler."""

from dille.rules.decorators import multi_rule, rule
from dille.rules.evaluator import RuleEvaluationContext
from dille.rules.evaluators.data_.column_order import preserve_column_order
from dille.rules.evaluators.data_.data import (
    column_property_less_than,
    is_numeric_data,
    max_iqr,
    mean_and_variance_are_similar,
    no_missing_data,
    require_shape,
)
from dille.rules.evaluators.hyperparameters.hyperparameters import hyperparameter_pair_is_increasing

_CONSTRUCTOR = "sklearn.preprocessing.MinMaxScaler"
_FIT_METHODS = [f"{_CONSTRUCTOR}.fit", f"{_CONSTRUCTOR}.fit_transform"]


@rule(rule_id="MMS-0001", api_endpoint=_CONSTRUCTOR, tags=["deprecated", "hyperparameter"])
def valid_feature_range(context: RuleEvaluationContext) -> bool:
    """feature_range must contain an increasing lower and upper bound."""
    return hyperparameter_pair_is_increasing(context, "feature_range")


@multi_rule(
    rule_id="MMS-0101",
    api=_CONSTRUCTOR,
    endpoints=["fit", "fit_transform"],
    tags=["deprecated", "data"],
)
def input_is_numeric(context: RuleEvaluationContext) -> bool:
    """MinMaxScaler requires numeric input."""
    return is_numeric_data(data_parameter="X", context=context)


@multi_rule(
    rule_id="MMS-0102",
    api=_CONSTRUCTOR,
    endpoints=["fit", "fit_transform"],
    tags=["deprecated", "data"],
)
def no_missing_input_values(context: RuleEvaluationContext) -> bool:
    """Missing values propagate through the transformation."""
    return no_missing_data(data_parameter="X", context=context)


@multi_rule(
    rule_id="MMS-0103",
    api=_CONSTRUCTOR,
    endpoints=["fit", "fit_transform"],
    tags=["deprecated", "data"],
)
def input_is_two_dimensional(context: RuleEvaluationContext) -> bool:
    """Scaler input must have sample and feature dimensions."""
    return require_shape(context, "X", 2)


@multi_rule(
    rule_id="MMS-0104",
    api=_CONSTRUCTOR,
    endpoints=["fit", "fit_transform"],
    tags=["deprecated", "data"],
)
def limit_mad_outliers_on_fit(context: RuleEvaluationContext) -> bool:
    """MinMaxScaler is sensitive to extreme feature outliers."""
    return column_property_less_than(data_parameter="X", context=context, property_name="max_mad_score", threshold=3)


@multi_rule(
    rule_id="MMS-0105",
    api=_CONSTRUCTOR,
    endpoints=["fit", "fit_transform"],
    tags=["deprecated", "data"],
)
def limit_iqr_outliers_on_fit(context: RuleEvaluationContext) -> bool:
    """MinMaxScaler is sensitive to IQR outliers."""
    return max_iqr(data_parameter="X", context=context, iqr_ratio=1.5)


@rule(rule_id="MMS-0201", api_endpoint=f"{_CONSTRUCTOR}.transform", tags=["deprecated", "structural"])
def preserve_fitted_column_order(context: RuleEvaluationContext) -> bool:
    """Transform data must preserve the feature order used during fitting."""
    return preserve_column_order(context, target="X", other_methods=_FIT_METHODS, other_target="X")


@rule(rule_id="MMS-0202", api_endpoint=f"{_CONSTRUCTOR}.transform", tags=["deprecated", "structural", "data"])
def fitted_and_transform_distributions_are_similar(context: RuleEvaluationContext) -> bool:
    """The transform data distribution should be similar to the fitted distribution."""
    return mean_and_variance_are_similar(context, target="X", other_methods=_FIT_METHODS, other_target="X", min_p_value=0.05)


@rule(rule_id="MMS-0203", api_endpoint=f"{_CONSTRUCTOR}.transform", tags=["deprecated", "data"])
def limit_mad_outliers_on_transform(context: RuleEvaluationContext) -> bool:
    """MinMaxScaler is sensitive to extreme transform-time outliers."""
    return column_property_less_than(data_parameter="X", context=context, property_name="max_mad_score", threshold=3)


@rule(rule_id="MMS-0204", api_endpoint=f"{_CONSTRUCTOR}.transform", tags=["deprecated", "data"])
def limit_iqr_outliers_on_transform(context: RuleEvaluationContext) -> bool:
    """MinMaxScaler is sensitive to transform-time IQR outliers."""
    return max_iqr(data_parameter="X", context=context, iqr_ratio=1.5)
