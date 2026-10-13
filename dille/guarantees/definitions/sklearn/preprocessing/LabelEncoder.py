from typing import Any

from dille.guarantees.calculator import GuaranteeCalculationContext
from dille.guarantees.calculators.basics import inherit_property
from dille.guarantees.decorators import guarantee

ENDPOINT = "sklearn.preprocessing.LabelEncoder.fit_transform"


@guarantee(
    guarantee_id="label-encoder-hasna",
    api_endpoint=ENDPOINT,
    applies_to=("hasna",),
)
def label_encoder_hasna(context: GuaranteeCalculationContext) -> bool:
    return False


@guarantee(
    guarantee_id="label-encoder-inherited-properties",
    api_endpoint=ENDPOINT,
    applies_to=("*",),
    applies_not_to=("hasna",),
)
def label_encoder_inherited_properties(context: GuaranteeCalculationContext) -> Any:
    return inherit_property(context, data_parameter="y")
