"""Rules for pandas.DataFrame.fillna."""

from dille.rules.evaluator import RuleEvaluationContext
from dille.rules.evaluators.data import column_property_equals
from dille.rules.rule_registry import multi_rule


@multi_rule(
    rule_id="PF-0001",
    api="pandas",
    endpoints=["DataFrame.fillna", "core.frame.DataFrame.fillna"],
    tags=["deprecated", "data"],
)
def only_fill_when_missing_values_exist(context: RuleEvaluationContext) -> bool:
    """Avoid imputing a DataFrame that has no missing values."""
    return column_property_equals(
        data_parameter="self",
        context=context,
        property_name="hasna",
        expected_value=True,
    )
