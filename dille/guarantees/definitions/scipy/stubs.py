"""
Stubs of SciPy endpoints that analyzed code uses but that have no guarantees yet. Each stub is tagged `not implemented`, which
the default configuration excludes, and raises a `GuaranteeNotImplementedError` for the properties it lists.
"""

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
