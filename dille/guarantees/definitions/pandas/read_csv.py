from typing import Any

from dille.guarantees.calculator import GuaranteeCalculationContext
from dille.guarantees.calculators.shadow import calculate_properties_with_shadow
from dille.guarantees.decorators import guarantee


@guarantee(
    guarantee_id="PRC-0001",
    api_endpoint="pandas.read_csv",
    applies_to=("*",),
)
def read_csv_shadow_properties(context: GuaranteeCalculationContext) -> Any:
    """
    The shadow calculator calculates every property of the data that `pandas.read_csv` reads, from the dataset that the
    configured backend loads, including its index and whether it is an array.
    """
    return calculate_properties_with_shadow(context)
