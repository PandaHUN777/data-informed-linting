from typing import Any

from dille.guarantees.calculator import GuaranteeCalculationContext
from dille.guarantees.calculators.index_lineage import INDEX_PROPERTIES
from dille.guarantees.decorators import guarantee
from dille.guarantees.definitions.pandas.read_csv import calculate_file_index_property
from dille.guarantees.guarantee_not_implemented_error import GuaranteeNotImplementedError


@guarantee(
    guarantee_id="PRE-0001",
    api_endpoint="pandas.read_excel",
    applies_to=("*",),
    applies_not_to=INDEX_PROPERTIES,
)
def read_excel_properties(context: GuaranteeCalculationContext) -> Any:
    # TODO: Calculate these with the shadow calculator, like `pandas.read_csv`. This requires an Excel engine (openpyxl,
    # xlrd, odfpy, pyxlsb, or python-calamine) as a dependency, and data loaders that are not specific to CSV files.
    raise GuaranteeNotImplementedError("Reading Excel files requires an Excel engine, which is not a dependency")


@guarantee(
    guarantee_id="PRE-0002",
    api_endpoint="pandas.read_excel",
    applies_to=INDEX_PROPERTIES,
)
def read_excel_index(context: GuaranteeCalculationContext) -> Any:
    """
    Like `pandas.read_csv`, the index follows from `index_col` (see `calculate_file_index_property`). The data of Excel
    files is not loaded (see PRE-0001), so only the name of an index that a key column gives by label is derivable.
    """
    index_property = calculate_file_index_property(context)
    return index_property
