from typing import Any

from dille.guarantees.calculator import GuaranteeCalculationContext
from dille.guarantees.calculators.pandas import (
    get_dummies_columns,
    get_dummies_mean,
    get_dummies_shape,
)
from dille.guarantees.decorators import guarantee
from dille.guarantees.calculators.basics import not_implemented_stub

ENDPOINT = "pandas.get_dummies"


@guarantee(guarantee_id="get-dummies-is-categorical", api_endpoint=ENDPOINT, applies_to=("is_categorical",))
def get_dummies_is_categorical(context: GuaranteeCalculationContext) -> bool:
    return False


@guarantee(guarantee_id="get-dummies-is-numeric", api_endpoint=ENDPOINT, applies_to=("is_numeric",))
def get_dummies_is_numeric(context: GuaranteeCalculationContext) -> bool:
    return True


@guarantee(guarantee_id="get-dummies-hasna", api_endpoint=ENDPOINT, applies_to=("hasna",))
def get_dummies_hasna(context: GuaranteeCalculationContext) -> bool:
    return False


@guarantee(guarantee_id="get-dummies-dtype", api_endpoint=ENDPOINT, applies_to=("dtype",))
def get_dummies_dtype(context: GuaranteeCalculationContext) -> str:
    return "bool"


@guarantee(guarantee_id="get-dummies-min", api_endpoint=ENDPOINT, applies_to=("min",))
def get_dummies_min(context: GuaranteeCalculationContext) -> int:
    return 0


@guarantee(guarantee_id="get-dummies-max", api_endpoint=ENDPOINT, applies_to=("max",))
def get_dummies_max(context: GuaranteeCalculationContext) -> int:
    return 1


@guarantee(guarantee_id="get-dummies-nunique", api_endpoint=ENDPOINT, applies_to=("nunique",))
def get_dummies_nunique(context: GuaranteeCalculationContext) -> int:
    return 2


@guarantee(guarantee_id="get-dummies-shape", api_endpoint=ENDPOINT, applies_to=("shape",))
def get_dummies_shape_guarantee(context: GuaranteeCalculationContext) -> tuple[int, int]:
    return get_dummies_shape(context)


@guarantee(guarantee_id="get-dummies-columns", api_endpoint=ENDPOINT, applies_to=("columns",))
def get_dummies_columns_guarantee(context: GuaranteeCalculationContext) -> list[str]:
    return list(get_dummies_columns(context))


@guarantee(guarantee_id="get-dummies-mean", api_endpoint=ENDPOINT, applies_to=("mean",))
def get_dummies_mean_guarantee(context: GuaranteeCalculationContext) -> Any:
    return get_dummies_mean(context)


@guarantee(
    guarantee_id="get-dummies-correlation-without-drop-first",
    api_endpoint=ENDPOINT,
    applies_to=("spearman", "pearson", "kendall"),
    precondition=lambda context: context.kwargs.get_const("drop_first") is False,
)
def get_dummies_correlation_without_drop_first(context: GuaranteeCalculationContext) -> int:
    return 1


@guarantee(
    guarantee_id="get-dummies-correlation-with-drop-first",
    api_endpoint=ENDPOINT,
    applies_to=("spearman", "pearson", "kendall"),
    precondition=lambda context: context.kwargs.get_const("drop_first") is True,
)
def get_dummies_correlation_with_drop_first(context: GuaranteeCalculationContext) -> Any:
    return not_implemented_stub(context)


@guarantee(
    guarantee_id="get-dummies-unimplemented-statistics",
    api_endpoint=ENDPOINT,
    applies_to=("l2_norm", "std", "variance"),
)
def get_dummies_unimplemented_statistics(context: GuaranteeCalculationContext) -> Any:
    return not_implemented_stub(context)
