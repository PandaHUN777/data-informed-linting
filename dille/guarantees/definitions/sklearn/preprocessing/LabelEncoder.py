from typing import Any

from dille.guarantees.calculator import GuaranteeCalculationContext
from dille.guarantees.calculators.basics import inherit_property
from dille.guarantees.calculators.sklearn_util import transformer_output_is_nd_array
from dille.guarantees.decorators import guarantee

_ENDPOINT = "sklearn.preprocessing.LabelEncoder.fit_transform"


@guarantee(
    guarantee_id="LE-0001",
    api_endpoint=_ENDPOINT,
    applies_to=("hasna",),
)
def label_encoder_hasna(context: GuaranteeCalculationContext) -> bool:
    return False


@guarantee(
    guarantee_id="LE-0002",
    api_endpoint=_ENDPOINT,
    applies_to=("*",),
    applies_not_to=("hasna", "is_nd_array"),
)
def label_encoder_inherited_properties(context: GuaranteeCalculationContext) -> Any:
    return inherit_property(context, data_parameter="y")


@guarantee(
    guarantee_id="LE-0003",
    api_endpoint=_ENDPOINT,
    applies_to=("is_nd_array",),
)
def label_encoder_is_nd_array(context: GuaranteeCalculationContext) -> bool:
    return transformer_output_is_nd_array(context)
