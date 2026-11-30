"""
Stubs of NumPy endpoints that analyzed code uses but that have no guarantees yet. Each stub is tagged `not implemented`, which
the default configuration excludes, and raises a `GuaranteeNotImplementedError` for the properties it lists.
"""

from typing import NoReturn

from dille.guarantees.calculator import GuaranteeCalculationContext
from dille.guarantees.decorators import guarantee
from dille.guarantees.guarantee_not_implemented_error import GuaranteeNotImplementedError


@guarantee(
    guarantee_id="NPS-0001",
    api_endpoint="numpy.concatenate",
    applies_to=("columns",),
    tags=("not implemented",),
)
def numpy_concatenate_stub(context: GuaranteeCalculationContext) -> NoReturn:
    raise GuaranteeNotImplementedError()


@guarantee(
    guarantee_id="NPS-0002",
    api_endpoint="numpy.ravel",
    applies_to=("columns",),
    tags=("not implemented",),
)
def numpy_ravel_stub(context: GuaranteeCalculationContext) -> NoReturn:
    raise GuaranteeNotImplementedError()


@guarantee(
    guarantee_id="NPS-0003",
    api_endpoint="numpy.array.ravel",
    applies_to=("columns",),
    tags=("not implemented",),
)
def numpy_array_ravel_stub(context: GuaranteeCalculationContext) -> NoReturn:
    raise GuaranteeNotImplementedError()


@guarantee(
    guarantee_id="NPS-0004",
    api_endpoint="numpy.array.reshape",
    applies_to=("columns",),
    tags=("not implemented",),
)
def numpy_array_reshape_stub(context: GuaranteeCalculationContext) -> NoReturn:
    raise GuaranteeNotImplementedError()


@guarantee(
    guarantee_id="NPS-0005",
    api_endpoint="numpy.reshape",
    applies_to=("columns",),
    tags=("not implemented",),
)
def numpy_reshape_stub(context: GuaranteeCalculationContext) -> NoReturn:
    raise GuaranteeNotImplementedError()


@guarantee(
    guarantee_id="NPS-0006",
    api_endpoint="numpy.array.tolist",
    applies_to=("columns",),
    tags=("not implemented",),
)
def numpy_array_tolist_stub(context: GuaranteeCalculationContext) -> NoReturn:
    raise GuaranteeNotImplementedError()


@guarantee(
    guarantee_id="NPS-0007",
    api_endpoint="numpy.asarray",
    applies_to=("columns",),
    tags=("not implemented",),
)
def numpy_asarray_stub(context: GuaranteeCalculationContext) -> NoReturn:
    raise GuaranteeNotImplementedError()


@guarantee(
    guarantee_id="NPS-0008",
    api_endpoint="numpy.asanyarray",
    applies_to=("columns",),
    tags=("not implemented",),
)
def numpy_asanyarray_stub(context: GuaranteeCalculationContext) -> NoReturn:
    raise GuaranteeNotImplementedError()


@guarantee(
    guarantee_id="NPS-0009",
    api_endpoint="numpy.array.astype",
    applies_to=("columns",),
    tags=("not implemented",),
)
def numpy_array_astype_stub(context: GuaranteeCalculationContext) -> NoReturn:
    raise GuaranteeNotImplementedError()


@guarantee(
    guarantee_id="NPS-0010",
    api_endpoint="numpy.stack",
    applies_to=("columns",),
    tags=("not implemented",),
)
def numpy_stack_stub(context: GuaranteeCalculationContext) -> NoReturn:
    raise GuaranteeNotImplementedError()


@guarantee(
    guarantee_id="NPS-0011",
    api_endpoint="numpy.zeros",
    applies_to=("columns",),
    tags=("not implemented",),
)
def numpy_zeros_stub(context: GuaranteeCalculationContext) -> NoReturn:
    raise GuaranteeNotImplementedError()


@guarantee(
    guarantee_id="NPS-0012",
    api_endpoint="numpy.append",
    applies_to=("columns",),
    tags=("not implemented",),
)
def numpy_append_stub(context: GuaranteeCalculationContext) -> NoReturn:
    raise GuaranteeNotImplementedError()


@guarantee(
    guarantee_id="NPS-0013",
    api_endpoint="numpy.delete",
    applies_to=("columns",),
    tags=("not implemented",),
)
def numpy_delete_stub(context: GuaranteeCalculationContext) -> NoReturn:
    raise GuaranteeNotImplementedError()


@guarantee(
    guarantee_id="NPS-0014",
    api_endpoint="numpy.split",
    applies_to=("columns",),
    tags=("not implemented",),
)
def numpy_split_stub(context: GuaranteeCalculationContext) -> NoReturn:
    raise GuaranteeNotImplementedError()


@guarantee(
    guarantee_id="NPS-0015",
    api_endpoint="numpy.random.permutation",
    applies_to=("columns",),
    tags=("not implemented",),
)
def numpy_random_permutation_stub(context: GuaranteeCalculationContext) -> NoReturn:
    raise GuaranteeNotImplementedError()


@guarantee(
    guarantee_id="NPS-0016",
    api_endpoint="numpy.log1p",
    applies_to=("columns",),
    tags=("not implemented",),
)
def numpy_log1p_stub(context: GuaranteeCalculationContext) -> NoReturn:
    raise GuaranteeNotImplementedError()


@guarantee(
    guarantee_id="NPS-0017",
    api_endpoint="numpy.cbrt",
    applies_to=("columns",),
    tags=("not implemented",),
)
def numpy_cbrt_stub(context: GuaranteeCalculationContext) -> NoReturn:
    raise GuaranteeNotImplementedError()


@guarantee(
    guarantee_id="NPS-0018",
    api_endpoint="numpy.nan_to_num",
    applies_to=("columns",),
    tags=("not implemented",),
)
def numpy_nan_to_num_stub(context: GuaranteeCalculationContext) -> NoReturn:
    raise GuaranteeNotImplementedError()


@guarantee(
    guarantee_id="NPS-0019",
    api_endpoint="numpy.load",
    applies_to=("columns",),
    tags=("not implemented",),
)
def numpy_load_stub(context: GuaranteeCalculationContext) -> NoReturn:
    raise GuaranteeNotImplementedError()
