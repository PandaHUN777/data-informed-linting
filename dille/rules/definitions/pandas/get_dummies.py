"""Rules for pandas.get_dummies."""

from dille.rules.decorators import rule
from dille.rules.evaluator import RuleEvaluationContext
from dille.rules.evaluators.data_.data import data_is_categorical, no_high_cardinality

ENDPOINT = "pandas.get_dummies"


@rule(rule_id="PD-0001", api_endpoint=ENDPOINT, tags=["deprecated", "data"])
def input_is_categorical(context: RuleEvaluationContext) -> bool:
    """The input data to get_dummies should be categorical."""
    return data_is_categorical(data_parameter="data", context=context)


@rule(rule_id="PD-0002", api_endpoint=ENDPOINT, tags=["deprecated", "data"])
def input_cardinality_is_limited(context: RuleEvaluationContext) -> bool:
    """High-cardinality input features can create a very wide encoded matrix."""
    return no_high_cardinality(data_parameter="data", context=context, max_cardinality=100)
