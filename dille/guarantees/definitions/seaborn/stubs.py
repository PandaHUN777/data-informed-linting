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


@guarantee(
    guarantee_id="SBS-0002",
    api_endpoint="seaborn.load_dataset.dropna",
    applies_to=("columns",),
    tags=("not implemented",),
)
def seaborn_load_dataset_dropna_stub(context: GuaranteeCalculationContext) -> NoReturn:
    raise GuaranteeNotImplementedError()


@guarantee(
    guarantee_id="SBS-0003",
    api_endpoint="seaborn.load_dataset.dropna.drop",
    applies_to=("columns",),
    tags=("not implemented",),
)
def seaborn_load_dataset_dropna_drop_stub(context: GuaranteeCalculationContext) -> NoReturn:
    raise GuaranteeNotImplementedError()
