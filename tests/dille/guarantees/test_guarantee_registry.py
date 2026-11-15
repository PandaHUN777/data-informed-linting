import dataclasses
import inspect
import re
from typing import get_type_hints

import pytest

from dille.guarantees.calculator import GuaranteeCalculationContext
from dille.guarantees.decorators import NON_DERIVABLE_TAG, guarantee, multi_non_derivable_guarantee, non_derivable_guarantee
from dille.guarantees.guarantee import Guarantee
from dille.guarantees.guarantee_registry import GuaranteeRegistry
from dille.guarantees.non_derivable_guarantee import NonDerivableGuarantee, calculate_not_derivable

_NOT_DERIVABLE_REASON = "no transformation rule exists"


@guarantee(
    guarantee_id="TEST-G-0001",
    api_endpoint="test.transform",
    applies_to=("test_property",),
)
def inline_guarantee(context: GuaranteeCalculationContext):
    return context.property_name


@non_derivable_guarantee(
    guarantee_id="TEST-G-0002",
    api_endpoint="test.transform",
    applies_to=("test_property",),
    reason=_NOT_DERIVABLE_REASON,
)
def inline_non_derivable_guarantee() -> None: ...


@multi_non_derivable_guarantee(
    guarantee_id="TEST-G-0003",
    api_endpoints=("test.transform", "test.fit_transform"),
    applies_to=("test_property",),
    reason=_NOT_DERIVABLE_REASON,
)
def inline_multi_non_derivable_guarantee() -> None: ...


def test_discover_guarantees_from_definition_package():
    registry = GuaranteeRegistry()
    registry.discover_package()

    guarantees = registry.all()
    assert guarantees
    assert all(isinstance(guarantee, Guarantee) for guarantee in guarantees)
    assert len({guarantee.id for guarantee in guarantees}) == len(guarantees)
    assert all(re.fullmatch(r"[A-Z]{2,4}-00\d{2}(?:-\d+)?", guarantee.id) for guarantee in guarantees)


def test_guarantee_calculators_accept_calculation_context():
    registry = GuaranteeRegistry()
    registry.discover_package()

    for entry in registry.all():
        if entry.calculator is None:
            continue
        parameters = list(inspect.signature(entry.calculator).parameters.values())
        assert len(parameters) == 1, "A guarantee calculator must have one context parameter."
        hints = get_type_hints(entry.calculator)
        assert hints[parameters[0].name] is GuaranteeCalculationContext


def test_each_endpoint_maps_to_its_registered_guarantees():
    registry = GuaranteeRegistry()
    registry.discover_package()

    for entry in registry.all():
        assert entry in registry.for_endpoint(entry.api_endpoint)


def test_inject_accepts_decorated_guarantee_functions():
    registry = GuaranteeRegistry()

    registry.inject((inline_guarantee,))

    [entry] = registry.all()
    # The decorator wraps the calculator to raise its exceptions as `GuaranteeCalculationError`.
    assert getattr(entry.calculator, "__wrapped__", None) is inline_guarantee
    assert dataclasses.replace(entry, calculator=inline_guarantee) == Guarantee(
        id="TEST-G-0001",
        name="inline_guarantee",
        api_endpoint="test.transform",
        applies_to=("test_property",),
        calculator=inline_guarantee,
    )


def test_inject_accepts_decorated_non_derivable_guarantee_functions():
    registry = GuaranteeRegistry()

    registry.inject((inline_non_derivable_guarantee, inline_multi_non_derivable_guarantee))

    expected = [
        NonDerivableGuarantee(
            id=guarantee_id,
            name=name,
            api_endpoint=api_endpoint,
            applies_to=("test_property",),
            tags={NON_DERIVABLE_TAG},
            calculator=calculate_not_derivable,
            reason=_NOT_DERIVABLE_REASON,
        )
        for guarantee_id, name, api_endpoint in [
            ("TEST-G-0002", "inline_non_derivable_guarantee", "test.transform"),
            ("TEST-G-0003-1", "inline_multi_non_derivable_guarantee", "test.transform"),
            ("TEST-G-0003-2", "inline_multi_non_derivable_guarantee", "test.fit_transform"),
        ]
    ]
    assert registry.all() == expected


def test_only_non_derivable_guarantees_carry_the_non_derivable_tag():
    registry = GuaranteeRegistry()
    registry.discover_package()

    non_derivable = [entry for entry in registry.all() if isinstance(entry, NonDerivableGuarantee)]
    derivable = [entry for entry in registry.all() if not isinstance(entry, NonDerivableGuarantee)]
    # Guards the assertions below against silently checking nothing.
    assert len(non_derivable) > 0
    assert len(derivable) > 0
    assert all(NON_DERIVABLE_TAG in entry.tags for entry in non_derivable)
    assert all(NON_DERIVABLE_TAG not in entry.tags for entry in derivable)


def test_non_derivable_tag_is_added_to_specified_tags():
    @non_derivable_guarantee(
        guarantee_id="TEST-G-0004",
        api_endpoint="test.transform",
        applies_to=("test_property",),
        reason=_NOT_DERIVABLE_REASON,
        tags=["custom"],
    )
    def tagged_non_derivable_guarantee() -> None: ...

    registry = GuaranteeRegistry()
    registry.inject((tagged_non_derivable_guarantee,))

    [entry] = registry.all()
    assert entry.tags == {"custom", NON_DERIVABLE_TAG}


def test_non_derivable_guarantee_requires_a_reason():
    with pytest.raises(ValueError, match="must state a reason"):
        NonDerivableGuarantee(
            id="TEST-G-0005",
            name="without_reason",
            api_endpoint="test.transform",
            applies_to=("test_property",),
            calculator=calculate_not_derivable,
            reason=" ",
        )
