"""
Stubs of statsmodels endpoints that analyzed code uses but that have no guarantees yet. Each stub is tagged `not implemented`,
which the default configuration excludes, and raises a `GuaranteeNotImplementedError` for the properties it lists.
"""

from typing import NoReturn

from dille.guarantees.calculator import GuaranteeCalculationContext
from dille.guarantees.decorators import guarantee
from dille.guarantees.guarantee_not_implemented_error import GuaranteeNotImplementedError


@guarantee(
    guarantee_id="SMS-0001",
    api_endpoint="statsmodels.api.add_constant",
    applies_to=("columns",),
    tags=("not implemented",),
)
def statsmodels_api_add_constant_stub(context: GuaranteeCalculationContext) -> NoReturn:
    raise GuaranteeNotImplementedError()
