"""Rules for sklearn.preprocessing.LabelEncoder."""

from dille.rules.decorators import multi_rule
from dille.rules.evaluator import RuleEvaluationContext
from dille.rules.evaluators.data_.data import (
    data_is_categorical,
    more_than_one_label,
    no_high_cardinality,
    no_missing_data,
    require_shape,
)

_API = "sklearn.preprocessing.LabelEncoder"


@multi_rule(
    rule_id="LE-0101",
    api=_API,
    endpoints=["fit", "fit_transform"],
    tags=["deprecated", "data"],
)
def target_is_one_dimensional(context: RuleEvaluationContext) -> bool:
    """LabelEncoder expects a one-dimensional target."""
    return require_shape(context, "y", 1)


@multi_rule(
    rule_id="LE-0102",
    api=_API,
    endpoints=["fit", "fit_transform"],
    tags=["deprecated", "data"],
)
def target_has_no_missing_values(context: RuleEvaluationContext) -> bool:
    """The labels being encoded must not contain missing values."""
    return no_missing_data(data_parameter="y", context=context)


@multi_rule(
    rule_id="LE-0103",
    api=_API,
    endpoints=["fit", "fit_transform"],
    tags=["deprecated", "data"],
)
def target_is_categorical(context: RuleEvaluationContext) -> bool:
    """LabelEncoder should receive categorical labels."""
    return data_is_categorical(data_parameter="y", context=context)


@multi_rule(
    rule_id="LE-0104",
    api=_API,
    endpoints=["fit", "fit_transform"],
    tags=["deprecated", "data"],
)
def target_has_multiple_values(context: RuleEvaluationContext) -> bool:
    """The input must contain more than one distinct label."""
    return more_than_one_label(context, "y")


@multi_rule(
    rule_id="LE-0105",
    api=_API,
    endpoints=["fit", "fit_transform"],
    tags=["deprecated", "data"],
)
def target_cardinality_is_limited(context: RuleEvaluationContext) -> bool:
    """Very high label cardinality can make encoding less useful."""
    return no_high_cardinality(data_parameter="y", context=context, max_cardinality=100)
