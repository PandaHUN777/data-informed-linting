import logging
from collections.abc import Sequence

from astroid import nodes

from dille.rules.evaluator import RuleEvaluationContext
from dille.astroid_tools.kwargs.enriched_kwargs import build_enriched_kwargs_from_call
from dille.exceptions.dille_exception import DilleException

logger = logging.getLogger(__name__)


def preserve_column_order(
    context: RuleEvaluationContext, target: str, other_methods: str | Sequence[str], other_target: str
) -> bool:
    current = context.kwargs.get(target)
    if not isinstance(current, nodes.NodeNG):
        raise TypeError(f"{target} must be an astroid node")
    current_columns = context.state.property_resolver.get_properties(node=current, properties="columns")

    fit_call = context.state.call_tracer.get_last_call_of_type(context.call_node, other_methods)
    if fit_call is None:
        raise DilleException(f"Could not find any previous call matching {other_methods}")
    fit_kwargs = build_enriched_kwargs_from_call(fit_call, context.state)
    fitted_data = fit_kwargs.get(other_target)
    if not isinstance(fitted_data, nodes.NodeNG):
        raise TypeError(f"{other_target} in the fitted call must be an astroid node")
    fitted_columns = context.state.property_resolver.get_properties(node=fitted_data, properties="columns")
    return list(current_columns) == list(fitted_columns)
