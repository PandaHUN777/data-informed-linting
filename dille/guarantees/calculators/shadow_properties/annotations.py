import inspect
from collections.abc import Callable, Collection
from dataclasses import dataclass, field
from typing import Final, Literal, TypeAlias, TypeVar

from pandas import DataFrame

from dille.exceptions.dille_exception import DilleException
from dille.guarantees.calculator import GuaranteeCalculationContext
from dille.guarantees.calculators.shadow_properties.helper import preprocess_for_numerical_operation

T = TypeVar("T")
PropertyCalculator: TypeAlias = Callable[[GuaranteeCalculationContext, DataFrame], T]
ShadowPropertyInputType: TypeAlias = Literal["series", "dataset", "either"]

# Tags describe how a shadow property relates to the columns of a dataset, so guarantees can select every property that
# an operation affects in the same way. Load the properties with `shadow_properties.registry` and filter them by tag.
# A column statistic summarizes the values of a single column, independently of all other columns (e.g., `mean` or
# `nunique`): it is kept when other columns are added, removed, or relabelled, but changes when rows are added or
# removed. Type information, such as `dtype`, describes the column rather than its values, so it is not tagged as such.
COLUMN_STATISTIC_TAG = "column_statistic"
# A correlation maps the label of every column to the correlation of the target column with that column.
CORRELATION_TAG = "correlation"

_PROPERTY_FLAG = "__dille_property"

_CONTEXT_PARAMETER = "context"
_DATASET_PARAMETER = "dataset"
_SERIES_PARAMETER = "series"

_LEGAL_METHOD_PARAMETERS: Final[frozenset[str]] = frozenset({_CONTEXT_PARAMETER, _DATASET_PARAMETER, _SERIES_PARAMETER})


@dataclass(frozen=True, kw_only=True)
class ShadowProperty:
    """A property that the shadow calculator calculates on a dataset, as registered with `shadow_property`."""

    name: str
    input_type: ShadowPropertyInputType
    tags: frozenset[str] = field(default_factory=frozenset)
    calculator: PropertyCalculator


def shadow_property(
    input_type: ShadowPropertyInputType = "series",
    *,
    is_numerical: bool = False,
    tags: Collection[str] = tuple(),
):
    def __shadow_property_decorator(
        property_calculator: Callable[..., T],
    ) -> Callable[[GuaranteeCalculationContext, DataFrame], T]:
        # Method parameter validation.
        sig = inspect.signature(property_calculator)
        parameter_keys = set(sig.parameters.keys())
        for param_name in parameter_keys:
            if param_name not in _LEGAL_METHOD_PARAMETERS:
                raise ValueError(
                    f'Parameters of {property_calculator} must be a subset of {_LEGAL_METHOD_PARAMETERS}, not  "{param_name}".'
                )

        def __shadow_property_wrapper(context: GuaranteeCalculationContext, dataset: DataFrame) -> T:
            # Property calculator input validation.
            if input_type == "dataset" and context.target_column is not None:
                raise DilleException(f"When {input_type=}, target column cannot be set")
            elif input_type == "series" and context.target_column is None:
                raise DilleException(f"When {input_type=}, target column must be set")

            # Construct property method kwargs.
            kwargs = dict()
            if _CONTEXT_PARAMETER in parameter_keys:
                kwargs[_CONTEXT_PARAMETER] = context
            if _DATASET_PARAMETER in parameter_keys:
                kwargs[_DATASET_PARAMETER] = dataset
            if _SERIES_PARAMETER in parameter_keys and context.target_column is not None:
                series = dataset[context.target_column]
                if is_numerical:
                    # Optional preprocesssing for numerical operations.
                    series = preprocess_for_numerical_operation(series)
                kwargs[_SERIES_PARAMETER] = series

            # Calculate property
            prop = property_calculator(**kwargs)
            return prop

        # Construct wrapper.
        wrapper = __shadow_property_wrapper
        new_property = ShadowProperty(
            name=property_calculator.__name__,
            input_type=input_type,
            tags=frozenset(tags),
            calculator=wrapper
        )
        _tattoo_wrapper(wrapper, new_property)
        return wrapper

    # Decorator input validation.
    if is_numerical and not (input_type == "series" or input_type == "either"):
        raise ValueError(f"You cannot set {is_numerical=} when {input_type=}")
    return __shadow_property_decorator


def _tattoo_wrapper(wrapper: Callable, shadow_property: ShadowProperty) -> None:
    setattr(wrapper, _PROPERTY_FLAG, shadow_property)


def get_shadow_property(wrapper: object) -> ShadowProperty | None:
    prop = getattr(wrapper, _PROPERTY_FLAG, None)
    return prop
