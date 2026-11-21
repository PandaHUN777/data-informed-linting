from typing import Any

from dille.guarantees.calculator import GuaranteeCalculationContext
from dille.guarantees.calculators.basics import inherit_property
from dille.guarantees.calculators.index_lineage import INDEX_PROPERTIES
from dille.guarantees.decorators import guarantee


@guarantee(
    guarantee_id="NA-0001",
    api_endpoint="numpy.array",
    applies_to=("*",),
    applies_not_to=("is_nd_array", *INDEX_PROPERTIES),
)
def array_inherits_properties(context: GuaranteeCalculationContext) -> Any:
    return inherit_property(context, data_parameter="object")


@guarantee(
    guarantee_id="NA-0008",
    api_endpoint="numpy.array",
    applies_to=("is_nd_array",),
)
def array_is_nd_array(context: GuaranteeCalculationContext) -> bool:
    return True
