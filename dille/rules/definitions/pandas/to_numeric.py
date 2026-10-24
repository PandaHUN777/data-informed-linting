"""Rules for pandas.to_numeric."""

from dille.rules.decorators import rule
from dille.rules.evaluator import RuleEvaluationContext
from dille.rules.evaluators.data_.data import require_shape, require_within_integer_range
from dille.rules.evaluators.hyperparameters.hyperparameters import has_expected_parameters

ENDPOINT = "pandas.to_numeric"


@rule(rule_id="PN-0001", api_endpoint=ENDPOINT, tags=["deprecated", "hyperparameter"])
def valid_errors_option(context: RuleEvaluationContext) -> bool:
    """errors must be ignore, raise, or coerce."""
    return has_expected_parameters(context.call_node, context, {"errors": ["ignore", "raise", "coerce"]})


@rule(rule_id="PN-0002", api_endpoint=ENDPOINT, tags=["deprecated", "hyperparameter"])
def valid_dtype_backend(context: RuleEvaluationContext) -> bool:
    """dtype_backend must be numpy_nullable, pyarrow, or its library default."""
    return has_expected_parameters(
        context.call_node,
        context,
        {"dtype_backend": ["numpy_nullable", "pyarrow", "no_default", "NO_DEFAULT"]},
    )


@rule(rule_id="PN-0003", api_endpoint=ENDPOINT, tags=["deprecated", "data"])
def input_is_one_dimensional(context: RuleEvaluationContext) -> bool:
    """pandas.to_numeric expects a one-dimensional input."""
    return require_shape(context, "arg", 1)


@rule(rule_id="PN-0004", api_endpoint=ENDPOINT, tags=["deprecated", "data", "hyperparameter"])
def downcast_integer_values_fit_int64(context: RuleEvaluationContext) -> bool:
    """Integer downcasting requires values representable by int64."""
    downcast_is_integer = has_expected_parameters(context.call_node, context, {"downcast": ["integer", "signed", "unsigned"]})
    if not downcast_is_integer:
        return True
    return require_within_integer_range(
        context,
        argument="arg",
        min_value=-(2**63),
        max_value=2**63 - 1,
    )


@rule(rule_id="PN-0005", api_endpoint=ENDPOINT, tags=["deprecated", "hyperparameter"])
def valid_downcast_option(context: RuleEvaluationContext) -> bool:
    """downcast must be None, integer, float, or unsigned."""
    return has_expected_parameters(
        context.call_node,
        context,
        {"downcast": [None, "integer", "float", "unsigned"]},
    )
