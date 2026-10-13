from typing import Any

from dille.guarantees.calculator import GuaranteeCalculationContext
from dille.guarantees.calculators.basics import inherit_property
from dille.guarantees.calculators.subscript import (
    column_count_after_subscript,
    columns_after_subscript,
    shape_after_subscript,
)
from dille.guarantees.decorators import guarantee

SUBSCRIPT_ENDPOINT = "dille.guarantees.subscript"


@guarantee(
    guarantee_id="subscript-columns",
    api_endpoint=SUBSCRIPT_ENDPOINT,
    applies_to=("columns",),
)
def subscript_columns(context: GuaranteeCalculationContext) -> list[str]:
    return columns_after_subscript(context)


@guarantee(
    guarantee_id="subscript-shape",
    api_endpoint=SUBSCRIPT_ENDPOINT,
    applies_to=("shape",),
)
def subscript_shape(context: GuaranteeCalculationContext) -> tuple[int, int]:
    return shape_after_subscript(context)


@guarantee(
    guarantee_id="subscript-column-count",
    api_endpoint=SUBSCRIPT_ENDPOINT,
    applies_to=("column_count",),
)
def subscript_column_count(context: GuaranteeCalculationContext) -> int:
    return column_count_after_subscript(context)


@guarantee(
    guarantee_id="subscript-inherited-property",
    api_endpoint=SUBSCRIPT_ENDPOINT,
    applies_to=("*",),
    applies_not_to=("columns", "shape", "column_count"),
)
def subscript_inherited_property(context: GuaranteeCalculationContext) -> Any:
    return inherit_property(context, data_parameter="self")
