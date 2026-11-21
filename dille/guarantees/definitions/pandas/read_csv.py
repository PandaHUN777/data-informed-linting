from typing import Any

from dille.guarantees.calculator import GuaranteeCalculationContext
from dille.guarantees.calculators.index_lineage import INDEX_PROPERTIES
from dille.guarantees.calculators.shadow import calculate_properties_with_shadow
from dille.guarantees.decorators import guarantee


@guarantee(
    guarantee_id="PRC-0001",
    api_endpoint="pandas.read_csv",
    applies_to=("*",),
    applies_not_to=("is_nd_array", *INDEX_PROPERTIES),
)
def read_csv_shadow_properties(context: GuaranteeCalculationContext) -> Any:
    return calculate_properties_with_shadow(context)


@guarantee(
    guarantee_id="PRC-0002",
    api_endpoint="pandas.read_csv",
    applies_to=("is_nd_array",),
)
def read_csv_is_nd_array(context: GuaranteeCalculationContext) -> bool:
    """`pandas.read_csv` always returns a DataFrame. This needs no shadow calculation, so precomputed files need not
    contain it."""
    return False
