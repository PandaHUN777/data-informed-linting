from typing import Any

from dille.guarantees.calculator import GuaranteeCalculationContext
from dille.guarantees.calculators.shadow import calculate_properties_with_shadow
from dille.guarantees.decorators import guarantee


@guarantee(
    guarantee_id="pandas-read-csv-shadow-properties",
    api_endpoint="pandas.read_csv",
    applies_to=("*",),
)
def read_csv_shadow_properties(context: GuaranteeCalculationContext) -> Any:
    return calculate_properties_with_shadow(context)
