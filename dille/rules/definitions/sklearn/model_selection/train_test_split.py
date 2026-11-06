from dille.rules.decorators import rule
from dille.rules.evaluator import RuleEvaluationContext
from dille.rules.evaluators.sklearn_endpoint_sets import (
    ILLEGAL_STATEFUL_TRANSFORMATION_ENDPOINTS as _ILLEGAL_STATEFUL_TRANSFORMATION_ENDPOINTS,
)
from dille.rules.evaluators.structural.illegal_stateful_transformations import (
    has_illegal_stateful_transformation_before_splitting,
)

_API_ENDPOINT = "sklearn.model_selection.train_test_split"


@rule(rule_id="TTS-0201", api_endpoint=_API_ENDPOINT, tags=["structural", "tosem-s1", "tosem"])
def no_illegal_stateful_transformations_before_splitting(context: RuleEvaluationContext) -> bool:
    splitting_endpoint = context.call_node
    has_illegal_transformation = has_illegal_stateful_transformation_before_splitting(
        context,
        splitting_endpoint=splitting_endpoint,
        dataset_parameter_name="arrays",
        illegal_transformations=_ILLEGAL_STATEFUL_TRANSFORMATION_ENDPOINTS,
    )
    return not has_illegal_transformation
