from typing import Any

from dille.guarantees.calculator import GuaranteeCalculationContext
from dille.guarantees.calculators.basics import inherit_property
from dille.guarantees.calculators.pandas import no_hasna_when_input_is_valid
from dille.guarantees.decorators import guarantee

ENDPOINT = "pandas.to_numeric"


def _errors_is(context: GuaranteeCalculationContext, expected: str) -> bool:
    return context.kwargs.get_const("errors") == expected


@guarantee(
    guarantee_id="pandas-to-numeric-raise-hasna",
    api_endpoint=ENDPOINT,
    applies_to=("hasna",),
    precondition=lambda context: _errors_is(context, "raise"),
)
def to_numeric_raise_hasna(context: GuaranteeCalculationContext) -> bool:
    return False


@guarantee(
    guarantee_id="pandas-to-numeric-ignore-hasna",
    api_endpoint=ENDPOINT,
    applies_to=("hasna",),
    precondition=lambda context: _errors_is(context, "ignore"),
)
def to_numeric_ignore_hasna(context: GuaranteeCalculationContext) -> Any:
    return inherit_property(context, data_parameter="arg")


@guarantee(
    guarantee_id="pandas-to-numeric-coerce-hasna",
    api_endpoint=ENDPOINT,
    applies_to=("hasna",),
    precondition=lambda context: _errors_is(context, "coerce"),
)
def to_numeric_coerce_hasna(context: GuaranteeCalculationContext) -> bool:
    return no_hasna_when_input_is_valid(context)


@guarantee(
    guarantee_id="pandas-to-numeric-inherited-properties",
    api_endpoint=ENDPOINT,
    applies_to=("*",),
    applies_not_to=("hasna",),
)
def to_numeric_inherited_properties(context: GuaranteeCalculationContext) -> Any:
    return inherit_property(context, data_parameter="arg")
