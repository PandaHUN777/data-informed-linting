from typing import NoReturn

from dille.guarantees.calculator import GuaranteeCalculationContext
from dille.guarantees.decorators import guarantee
from dille.guarantees.guarantee_not_implemented_error import GuaranteeNotImplementedError


@guarantee(
    guarantee_id="SBS-0001",
    api_endpoint="seaborn.load_dataset",
    applies_to=("columns",),
    tags=("not implemented",),
)
def seaborn_load_dataset_stub(context: GuaranteeCalculationContext) -> NoReturn:
    raise GuaranteeNotImplementedError()
