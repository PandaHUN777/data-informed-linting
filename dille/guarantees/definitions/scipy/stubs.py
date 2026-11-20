from typing import NoReturn

from dille.guarantees.calculator import GuaranteeCalculationContext
from dille.guarantees.decorators import guarantee
from dille.guarantees.guarantee_not_implemented_error import GuaranteeNotImplementedError


@guarantee(
    guarantee_id="SPS-0001",
    api_endpoint="scipy.sparse.hstack",
    applies_to=("columns",),
    tags=("not implemented",),
)
def scipy_sparse_hstack_stub(context: GuaranteeCalculationContext) -> NoReturn:
    raise GuaranteeNotImplementedError()
