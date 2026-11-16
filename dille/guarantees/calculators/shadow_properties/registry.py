"""
Discovers the shadow properties: the functions decorated with `shadow_property` in the modules of a package. Callers
filter the loaded properties as they need, e.g., by tag:

    statistics = [name for name, prop in load_shadow_properties().items() if COLUMN_STATISTIC_TAG in prop.tags]
"""

import importlib
import inspect
import logging
import pkgutil
from collections.abc import Mapping
from functools import cache
from types import MappingProxyType

from dille.guarantees.calculators.shadow_properties.annotations import (
    ShadowProperty,
    get_shadow_property,
)

logger = logging.getLogger(__name__)

DEFAULT_SHADOW_PROPERTIES_PACKAGE = "dille.guarantees.calculators.shadow_properties.properties"


# TODO: We might want to formalize this interface a little, like we did with guarantees and rules.
@cache
def load_shadow_properties(package_name: str = DEFAULT_SHADOW_PROPERTIES_PACKAGE) -> Mapping[str, ShadowProperty]:
    """
    Loads the shadow properties of every module in a package, by name. The modules are only imported once, so the
    result is cached and read-only.
    """
    package = importlib.import_module(package_name)
    shadow_properties = dict()
    for module_info in pkgutil.iter_modules(package.__path__):
        module_name = f"{package_name}.{module_info.name}"
        module = importlib.import_module(module_name)
        for calc_name, calc_func in inspect.getmembers(module, inspect.isfunction):
            prop_calc = get_shadow_property(calc_func)
            if prop_calc is None:
                continue
            if prop_calc.name in shadow_properties:
                raise ValueError(f"Duplicate shadow property calculator: {calc_name}")
            shadow_properties[calc_name] = prop_calc
    logger.info(f"Loaded {len(shadow_properties)} property calculators")
    read_only_shadow_properties = MappingProxyType(shadow_properties)
    return read_only_shadow_properties
