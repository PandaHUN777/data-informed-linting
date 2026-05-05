import importlib
from collections.abc import Callable
import inspect
import pkgutil
import logging
from typing import Any

from functools import cache
import pandas

from dille.data_loading.data_loader import get_loader_from_config
from dille.exceptions.dille_exception import DilleException
from dille.util.typing import is_standard_object
from dille.util.serialization.object_proxy import ObjectProxy
from dille.util.serialization.pandas_object_proxy import is_supported_pandas_object, build_pandas_object_proxy_from
from dille.guarantees.calculator import GuaranteeCalculationContext
from dille.guarantees.calculators.shadow_properties.annotations import IS_PROP_CALCULATOR_FLAG

logger = logging.getLogger(__name__)

SHADOW_DS_KEY = "_dille_shadow_dataset"
SUBPACKAGE_NAME = "dille.guarantees.calculators.shadow_properties.properties"


class ShadowPropertyException(DilleException):
    pass


@cache
def _load_property_calculators() -> dict[str, Callable]:
    """Loads all data generator methods."""
    subpackage = importlib.import_module(SUBPACKAGE_NAME)
    subpackage_path = subpackage.__path__

    property_calculators = dict()
    for module_info in pkgutil.iter_modules(subpackage_path):
        module_name = f"{SUBPACKAGE_NAME}.{module_info.name}"
        module = importlib.import_module(module_name)
        for name, func in inspect.getmembers(module, inspect.isfunction):
            is_generator = getattr(func, IS_PROP_CALCULATOR_FLAG, False)
            if not is_generator:
                continue
            if name in property_calculators:
                raise ValueError(f"Duplicate data generator name: '{name}'")
            property_calculators[name] = func
    logger.info(f"Loaded {len(property_calculators)} property calculators")
    return property_calculators


def _get_shadow_dataset(context: GuaranteeCalculationContext):
    if hasattr(context.call_node, SHADOW_DS_KEY):
        shadow_dataset = getattr(context.call_node, SHADOW_DS_KEY)
    else:
        loader = get_loader_from_config(context.config)
        try:
            shadow_dataset: pandas.DataFrame = loader(context)
        except Exception as ex:
            raise ShadowPropertyException("Loading shadow dataset raised an exception", context, ex)
        setattr(context.call_node, SHADOW_DS_KEY, shadow_dataset)
        if hasattr(shadow_dataset, "shape"):
            # Logging the size of the used dataset helps contextualizing
            # what amount of data we're dealing with when reading the logs.
            logger.info(f"Loaded new shadow dataset with shape {shadow_dataset.shape}")
        else:
            logger.info(f"Loaded new shadow dataset {shadow_dataset}")

    return shadow_dataset


def calculate_properties_with_shadow(context: GuaranteeCalculationContext) -> Any:
    logger.info(f'Attempting to calculate property "{context.property_name}" with shadow')
    # Grab the property from the stored file.
    shadow_dataset = _get_shadow_dataset(context)
    if context.config.data_backend == "precomputed":
        raw_prop = shadow_dataset(context=context)
    else:
        raw_prop = _load_from_real_dataframe(context, shadow_dataset)
    prop = _wrap_up_object(raw_prop)
    logger.info(f'Successfully calculated property "{context.property_name}" with shadow')
    return prop


def _load_from_real_dataframe(context, shadow_dataset):
    # Calculate the property.
    calculators = _load_property_calculators()
    if context.property_name not in calculators:
        raise ShadowPropertyException("Could not find property calculator", context)
    calculator = calculators[context.property_name]
    try:
        raw_prop = calculator(context, shadow_dataset)
        return raw_prop
    except Exception as ex:
        raise ShadowPropertyException("Property calculation raised an exception", context, ex)


def _wrap_up_object(raw_prop):
    # Wrapping the property if necessary.
    if is_standard_object(raw_prop) or isinstance(raw_prop, ObjectProxy):
        return raw_prop
    # Wrapping it as pandas object.
    if is_supported_pandas_object(obj=raw_prop):
        prop = build_pandas_object_proxy_from(obj=raw_prop)
        return prop
    # Wrapping it as a regular object.
    try:
        # NOTE Debugging tip: if it fails due to a recursion thing, just wrap
        # the obj in a `PandasSeriesObjectProxy`, if that doesn't work in a
        # `PandasDataFrameObjectProxy`. After that, idk.
        prop = ObjectProxy(obj=raw_prop)
        return prop
    except Exception as ex:
        raise ShadowPropertyException("Wrapping property raised an exception", raw_prop, ex)
