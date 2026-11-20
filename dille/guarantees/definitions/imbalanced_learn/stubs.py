from typing import NoReturn

from dille.guarantees.calculator import GuaranteeCalculationContext
from dille.guarantees.decorators import guarantee
from dille.guarantees.guarantee_not_implemented_error import GuaranteeNotImplementedError


@guarantee(
    guarantee_id="IMS-0001",
    api_endpoint="imblearn.pipeline.Pipeline.fit_resample",
    applies_to=("columns",),
    tags=("not implemented",),
)
def imblearn_pipeline_pipeline_fit_resample_stub(context: GuaranteeCalculationContext) -> NoReturn:
    raise GuaranteeNotImplementedError()


@guarantee(
    guarantee_id="IMS-0002",
    api_endpoint="imblearn.pipeline.make_pipeline.fit_resample",
    applies_to=("columns",),
    tags=("not implemented",),
)
def imblearn_pipeline_make_pipeline_fit_resample_stub(context: GuaranteeCalculationContext) -> NoReturn:
    raise GuaranteeNotImplementedError()
