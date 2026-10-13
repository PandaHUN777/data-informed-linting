from typing import Any

from dille.guarantees.calculator import GuaranteeCalculationContext
from dille.guarantees.calculators.basics import inherit_property
from dille.guarantees.decorators import guarantee


@guarantee(
    guarantee_id="numpy-array-inherits-properties",
    api_endpoint="numpy.array",
    applies_to=("*",),
)
def array_inherits_properties(context: GuaranteeCalculationContext) -> Any:
    return inherit_property(context, data_parameter="object")
