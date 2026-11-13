"""
Checks that every property addressed by a standard-library guarantee exists as a shadow property.

Shadow properties are the properties Dille can calculate directly from source data. A guarantee that
applies to a property without a shadow counterpart addresses a property no data source can provide, and
an `applies_not_to` entry without one excludes nothing. Both usually indicate a misspelled property name.
"""

from collections.abc import Collection, Iterable

import pytest

from dille.guarantees.calculators.shadow import DatasetCalculator
from dille.guarantees.guarantee import Guarantee
from dille.guarantees.guarantee_registry import GuaranteeRegistry

_WILDCARD_PROPERTY = "*"


def _discover_standard_guarantees() -> list[Guarantee]:
    registry = GuaranteeRegistry()
    registry.discover_package()
    guarantees = registry.all()
    return guarantees


_STANDARD_GUARANTEES = _discover_standard_guarantees()
_GUARANTEES_WITH_EXCLUSIONS = [definition for definition in _STANDARD_GUARANTEES if definition.applies_not_to is not None]


@pytest.fixture(scope="module")
def shadow_property_names() -> set[str]:
    # `DatasetCalculator.calculate_properties` looks properties up in this mapping,
    # so its keys are exactly the properties the shadow calculator can provide.
    calculator = DatasetCalculator()
    names = set(calculator._calculator_methods.keys())
    assert len(names) > 0, 'Did not load any calculator methods.'
    return names


def test_discovers_standard_guarantees_to_check() -> None:
    # Guards the parametrized tests below against silently running zero cases.
    assert len(_STANDARD_GUARANTEES) > 0
    assert len(_GUARANTEES_WITH_EXCLUSIONS) > 0


def test_reports_only_properties_without_shadow_calculator(shadow_property_names: set[str]) -> None:
    properties = (_WILDCARD_PROPERTY, "mean", "not_a_shadow_property")

    missing = _find_missing_shadow_properties(properties, shadow_property_names)

    assert missing == ["not_a_shadow_property"]


@pytest.mark.parametrize("guarantee_definition", _STANDARD_GUARANTEES, ids=lambda definition: definition.id)
def test_applies_to_contains_only_shadow_properties(guarantee_definition: Guarantee, shadow_property_names: set[str]) -> None:
    missing = _find_missing_shadow_properties(guarantee_definition.applies_to, shadow_property_names)

    assert (
        missing == list()
    ), f"Guarantee {guarantee_definition} applies to properties that are not shadow properties: {missing}"


@pytest.mark.parametrize("guarantee_definition", _GUARANTEES_WITH_EXCLUSIONS, ids=lambda definition: definition.id)
def test_applies_not_to_contains_only_shadow_properties(
    guarantee_definition: Guarantee, shadow_property_names: set[str]
) -> None:
    excluded_properties = guarantee_definition.applies_not_to or tuple()

    missing = _find_missing_shadow_properties(excluded_properties, shadow_property_names)

    assert missing == list(), f"Guarantee {guarantee_definition} excludes properties that are not shadow properties: {missing}"


def _find_missing_shadow_properties(properties: Iterable[str], shadow_properties: Collection[str]) -> list[str]:
    """Returns the addressed properties, other than the wildcard, that are not shadow properties."""
    missing = [
        property_name
        for property_name in properties
        if property_name != _WILDCARD_PROPERTY and property_name not in shadow_properties
    ]
    return missing
