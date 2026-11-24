import logging
from dataclasses import is_dataclass
from typing import Any

from dille.data_loading.base_pandas_loader import BasePandasReadCSVPropertyCalculator
from dille.data_loading.data_loader import get_csv_loader_from_config
from dille.exceptions.decorator import raise_as
from dille.guarantees.calculator import GuaranteeCalculationContext
from dille.guarantees.calculators.shadow_properties.registry import DEFAULT_SHADOW_PROPERTIES_PACKAGE, load_shadow_properties
from dille.util.serialization.object_proxy import ObjectProxy
from dille.util.serialization.pandas_object_proxy import build_pandas_object_proxy_from, is_supported_pandas_object
from dille.util.typing import is_standard_object

logger = logging.getLogger(__name__)


class CalculateShadowPropertyException(Exception):
    """Raised when calculating a shadow property fails."""


class DatasetCalculator:
    def __init__(self, subpackage_name: str = DEFAULT_SHADOW_PROPERTIES_PACKAGE) -> None:
        self._csv_calculators: dict[int, BasePandasReadCSVPropertyCalculator] = dict()
        shadow_properties = load_shadow_properties(subpackage_name)
        self._calculator_methods = {name: shadow_property.calculator for name, shadow_property in shadow_properties.items()}

    def get_csv_calculators(self) -> list[BasePandasReadCSVPropertyCalculator]:
        calcs = list(self._csv_calculators.values())
        return calcs

    @raise_as(CalculateShadowPropertyException)
    def calculate_properties(self, context: GuaranteeCalculationContext) -> Any:
        if context.property_name not in self._calculator_methods:
            raise KeyError(f"No shadow property calculator is registered for '{context.property_name}'")
        logger.debug(f'Attempting to calculate property "{context.property_name}" with shadow')
        # Grab the property from the stored file.
        prop_calculator = self._get_property_calculator(context)
        calculator = self._calculator_methods[context.property_name]
        raw_prop = prop_calculator.calculate(calculator, context)
        prop = _wrap_up_object(raw_prop)
        logger.debug(f'Successfully calculated property "{context.property_name}" with shadow')
        return prop

    def _get_property_calculator(self, context: GuaranteeCalculationContext) -> BasePandasReadCSVPropertyCalculator:
        """Gets the cached calculator if it exists, and otherwise builds it."""
        key = id(context.node)
        if key in self._csv_calculators:
            return self._csv_calculators[key]
        # We build one
        prop_calculator = get_csv_loader_from_config(context.state.config)
        prop_calculator.load_dataframe(context)
        self._csv_calculators[key] = prop_calculator
        logger.info(f"Loaded new dataset calculator {type(prop_calculator)}")
        return prop_calculator


_SINGLETON_PROP_CALCULATOR: "DatasetCalculator | None" = None


def load_property_calculator() -> DatasetCalculator:
    """
    Constructs singleton property calculator if none exists yet,
    and returns singleton afterwards.
    """
    global _SINGLETON_PROP_CALCULATOR
    if _SINGLETON_PROP_CALCULATOR is None:
        _SINGLETON_PROP_CALCULATOR = DatasetCalculator()
    return _SINGLETON_PROP_CALCULATOR


def reset_property_calculator():
    global _SINGLETON_PROP_CALCULATOR
    _SINGLETON_PROP_CALCULATOR = None


def calculate_properties_with_shadow(context: GuaranteeCalculationContext) -> Any:
    """Endpoint that can be specified in contracts to invoke this rule."""
    calculator = load_property_calculator()
    prop = calculator.calculate_properties(context)
    return prop


def _wrap_up_object(raw_prop: Any) -> ObjectProxy:
    """Turns any object into a serializable ObjectProxy object."""
    # Wrapping the property if necessary.
    if is_standard_object(raw_prop) or isinstance(raw_prop, ObjectProxy):
        return raw_prop
    # TODO: Instances of dataclasses (e.g., the `IndexLineage` values of `index_lineage`) are values in their own right,
    # which consumers check by type, so they are not wrapped. A registry of property types would make this explicit (#76).
    if is_dataclass(raw_prop) and not isinstance(raw_prop, type):
        return raw_prop
    # Wrapping it as pandas object.
    if is_supported_pandas_object(obj=raw_prop):
        prop = build_pandas_object_proxy_from(obj=raw_prop)
        return prop
    # Wrapping it as a regular object.
    # NOTE Debugging tip: if it fails due to a recursion thing, just wrap
    # the obj in a `PandasSeriesObjectProxy`, if that doesn't work in a
    # `PandasDataFrameObjectProxy`. After that, idk.
    prop = ObjectProxy(obj=raw_prop)
    return prop
