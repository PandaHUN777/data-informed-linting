from typing import Any

from dille.guarantees.calculator import GuaranteeCalculationContext
from dille.guarantees.calculators.basics import inherit_property
from dille.guarantees.calculators.index_lineage import INDEX_PROPERTIES
from dille.guarantees.calculators.pandas import no_hasna_when_input_is_valid
from dille.guarantees.decorators import guarantee

_ENDPOINT = "pandas.to_numeric"


def _errors_is(context: GuaranteeCalculationContext, expected: str) -> bool:
    kwargs = context.state.node_kwarg_resolver.get(context.node)
    result = kwargs.get_const(keyword="errors") == expected
    return result


@guarantee(
    guarantee_id="PN-0006",
    api_endpoint=_ENDPOINT,
    applies_to=("hasna",),
    precondition=lambda context: _errors_is(context, "raise"),
)
def to_numeric_raise_hasna(context: GuaranteeCalculationContext) -> bool:
    return False


@guarantee(
    guarantee_id="PN-0007",
    api_endpoint=_ENDPOINT,
    applies_to=("hasna",),
    precondition=lambda context: _errors_is(context, "ignore"),
)
def to_numeric_ignore_hasna(context: GuaranteeCalculationContext) -> Any:
    return inherit_property(context, data_parameter="arg")


@guarantee(
    guarantee_id="PN-0008",
    api_endpoint=_ENDPOINT,
    applies_to=("hasna",),
    precondition=lambda context: _errors_is(context, "coerce"),
)
def to_numeric_coerce_hasna(context: GuaranteeCalculationContext) -> bool:
    return no_hasna_when_input_is_valid(context)


@guarantee(
    guarantee_id="PN-0009",
    api_endpoint=_ENDPOINT,
    applies_to=("*",),
    applies_not_to=("hasna", *INDEX_PROPERTIES),
)
def to_numeric_inherited_properties(context: GuaranteeCalculationContext) -> Any:
    return inherit_property(context, data_parameter="arg")
