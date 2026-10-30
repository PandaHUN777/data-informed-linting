import inspect
from collections.abc import Callable
from typing import Any, Final, Literal, TypeAlias, TypeVar

from pandas import DataFrame

from dille.exceptions.dille_exception import DilleException
from dille.guarantees.calculator import GuaranteeCalculationContext
from dille.guarantees.calculators.shadow_properties.helper import preprocess_for_numerical_operation

T = TypeVar("T")
PropertyCalculator: TypeAlias = Callable[[GuaranteeCalculationContext, DataFrame], T]


_IS_PROP_CALCULATOR_FLAG = "__dille_is_property_calculator"
_PROP_CALCULATOR_NAME = "__dille_property_calculator_name"

_CONTEXT_PARAMETER = "context"
_DATASET_PARAMETER = "dataset"
_SERIES_PARAMETER = "series"

_LEGAL_METHOD_PARAMETERS: Final[frozenset[str]] = frozenset({_CONTEXT_PARAMETER, _DATASET_PARAMETER, _SERIES_PARAMETER})


def shadow_property(input_type: Literal["series", "dataset", "either"] = "series", *, is_numerical: bool = False):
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
        _tattoo_wrapper(wrapper, property_calculator)
        return wrapper

    # Decorator input validation.
    if is_numerical and not (input_type == "series" or input_type == "either"):
        raise ValueError(f"You cannot set {is_numerical=} when {input_type=}")
    return __shadow_property_decorator


def _tattoo_wrapper(wrapper: Callable, property_calculator: Callable):
    setattr(wrapper, _IS_PROP_CALCULATOR_FLAG, True)
    name = f"{property_calculator.__module__}.{property_calculator.__qualname__}"
    setattr(wrapper, _PROP_CALCULATOR_NAME, name)


def is_property_calculator(calc_func: Callable) -> bool:
    is_property_calculator = getattr(calc_func, _IS_PROP_CALCULATOR_FLAG, False)
    return is_property_calculator


def get_property_calculator_name(calc_func: Callable) -> Any | None:
    name = getattr(calc_func, _PROP_CALCULATOR_NAME, None)
    return name
