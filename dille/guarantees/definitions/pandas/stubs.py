"""
Stubs of pandas endpoints that analyzed code uses but that have no guarantees yet. Each stub is tagged `not implemented`, which
the default configuration excludes, and raises a `GuaranteeNotImplementedError` for the properties it lists.
"""

from typing import NoReturn

from dille.guarantees.calculator import GuaranteeCalculationContext
from dille.guarantees.decorators import guarantee
from dille.guarantees.guarantee_not_implemented_error import GuaranteeNotImplementedError


@guarantee(
    guarantee_id="PDS-0001",
    api_endpoint="pandas.DataFrame.to_numpy",
    applies_to=("columns",),
    tags=("not implemented",),
)
def pandas_dataframe_to_numpy_stub(context: GuaranteeCalculationContext) -> NoReturn:
    raise GuaranteeNotImplementedError()


@guarantee(
    guarantee_id="PDS-0002",
    api_endpoint="pandas.DataFrame.to_numpy.reshape",
    applies_to=("columns",),
    tags=("not implemented",),
)
def pandas_dataframe_to_numpy_reshape_stub(context: GuaranteeCalculationContext) -> NoReturn:
    raise GuaranteeNotImplementedError()


@guarantee(
    guarantee_id="PDS-0003",
    api_endpoint="pandas.DataFrame.values.reshape",
    applies_to=("columns",),
    tags=("not implemented",),
)
def pandas_dataframe_values_reshape_stub(context: GuaranteeCalculationContext) -> NoReturn:
    raise GuaranteeNotImplementedError()


@guarantee(
    guarantee_id="PDS-0004",
    api_endpoint="pandas.Series",
    applies_to=("columns",),
    tags=("not implemented",),
)
def pandas_series_stub(context: GuaranteeCalculationContext) -> NoReturn:
    raise GuaranteeNotImplementedError()


@guarantee(
    guarantee_id="PDS-0005",
    api_endpoint="pandas.DataFrame.tolist",
    applies_to=("columns",),
    tags=("not implemented",),
)
def pandas_dataframe_tolist_stub(context: GuaranteeCalculationContext) -> NoReturn:
    raise GuaranteeNotImplementedError()


@guarantee(
    guarantee_id="PDS-0006",
    api_endpoint="pandas.DataFrame.to_list",
    applies_to=("columns",),
    tags=("not implemented",),
)
def pandas_dataframe_to_list_stub(context: GuaranteeCalculationContext) -> NoReturn:
    raise GuaranteeNotImplementedError()


@guarantee(
    guarantee_id="PDS-0007",
    api_endpoint="pandas.DataFrame.apply",
    applies_to=("columns", "value_counts", "nunique", "shape"),
    tags=("not implemented",),
)
def pandas_dataframe_apply_stub(context: GuaranteeCalculationContext) -> NoReturn:
    raise GuaranteeNotImplementedError()


@guarantee(
    guarantee_id="PDS-0008",
    api_endpoint="pandas.DataFrame.head",
    applies_to=("columns",),
    tags=("not implemented",),
)
def pandas_dataframe_head_stub(context: GuaranteeCalculationContext) -> NoReturn:
    raise GuaranteeNotImplementedError()


@guarantee(
    guarantee_id="PDS-0009",
    api_endpoint="pandas.DataFrame.assign",
    applies_to=("columns",),
    tags=("not implemented",),
)
def pandas_dataframe_assign_stub(context: GuaranteeCalculationContext) -> NoReturn:
    raise GuaranteeNotImplementedError()


@guarantee(
    guarantee_id="PDS-0010",
    api_endpoint="pandas.DataFrame.idxmax",
    applies_to=("columns",),
    tags=("not implemented",),
)
def pandas_dataframe_idxmax_stub(context: GuaranteeCalculationContext) -> NoReturn:
    raise GuaranteeNotImplementedError()


@guarantee(
    guarantee_id="PDS-0011",
    api_endpoint="pandas.read_parquet",
    applies_to=("columns",),
    tags=("not implemented",),
)
def pandas_read_parquet_stub(context: GuaranteeCalculationContext) -> NoReturn:
    raise GuaranteeNotImplementedError()


@guarantee(
    guarantee_id="PDS-0012",
    api_endpoint="pandas.read_json",
    applies_to=("columns",),
    tags=("not implemented",),
)
def pandas_read_json_stub(context: GuaranteeCalculationContext) -> NoReturn:
    raise GuaranteeNotImplementedError()


@guarantee(
    guarantee_id="PDS-0013",
    api_endpoint="pandas.read_table",
    applies_to=("columns",),
    tags=("not implemented",),
)
def pandas_read_table_stub(context: GuaranteeCalculationContext) -> NoReturn:
    raise GuaranteeNotImplementedError()


@guarantee(
    guarantee_id="PDS-0014",
    api_endpoint="pandas.read_pickle",
    applies_to=("columns",),
    tags=("not implemented",),
)
def pandas_read_pickle_stub(context: GuaranteeCalculationContext) -> NoReturn:
    raise GuaranteeNotImplementedError()
