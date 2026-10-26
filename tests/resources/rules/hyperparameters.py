from dille.rules.decorators import rule
from dille.rules.evaluator import RuleEvaluationContext
from dille.rules.evaluators.hyperparameters.hyperparameters import hyperparameter_is_odd


@rule(
    rule_id="TEST-HP-0001",
    api_endpoint="sklearn.neighbors.KNeighborsClassifier",
    tags=["hyperparameter", "test"],
)
def hyperparameter_must_be_even(context: RuleEvaluationContext) -> bool:
    return not hyperparameter_is_odd(context, "n_neighbors")
