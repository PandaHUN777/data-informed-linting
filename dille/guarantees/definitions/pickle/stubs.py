from typing import NoReturn

from dille.guarantees.calculator import GuaranteeCalculationContext
from dille.guarantees.decorators import guarantee
from dille.guarantees.guarantee_not_implemented_error import GuaranteeNotImplementedError


@guarantee(
    guarantee_id="PKS-0001",
    api_endpoint="pickle.load",
    applies_to=("columns",),
    tags=("not implemented",),
)
def pickle_load_stub(context: GuaranteeCalculationContext) -> NoReturn:
    raise GuaranteeNotImplementedError()
