from dille.rules.evaluator import RuleEvaluationContext
from dille.rules.decorators import rule

API_ENDPOINT = 'sklearn.model_selection.train_test_split'


@rule(rule_id='TTS-0201', api_endpoint=API_ENDPOINT, tags=['structural', 'not implemented', 'jss-s1'])
def no_illegal_stateful_transformations_before_splitting(context: RuleEvaluationContext) -> bool:
    raise NotImplementedError('no_illegal_stateful_transformations_before_splitting')
