from collections.abc import Sequence

from dille.astroid_tools.kwargs.enriched_kwargs import build_enriched_kwargs_from_call
from dille.guarantees.calculator import GuaranteeCalculationContext


def get_target_from_previous_or_self(
    context: GuaranteeCalculationContext,
    *,
    target: str,
    previous_target: str | None = None,
    from_previous: Sequence[str] | None = None,
):
    if from_previous is not None:
        if previous_target is None:
            raise ValueError("previous_target is required when from_previous is provided")
        previous = from_previous
        target_call = context.state.call_tracer.get_last_call_of_type(context.node, previous)
        target_kwargs = build_enriched_kwargs_from_call(target_call, context.state)
        input_name = previous_target
    else:
        target_kwargs = context.kwargs
        input_name = target
    return target_kwargs.get(input_name)
