import dataclasses
import inspect
import itertools
import re
from collections import defaultdict
from typing import get_type_hints

import pytest

from dille.guarantees.calculator import GuaranteeCalculationContext
from dille.guarantees.decorators import NON_DERIVABLE_TAG, guarantee, multi_non_derivable_guarantee, non_derivable_guarantee
from dille.guarantees.guarantee import Guarantee
from dille.guarantees.guarantee_registry import GuaranteeRegistry
from dille.guarantees.non_derivable_guarantee import NonDerivableGuarantee, calculate_not_derivable

_NOT_DERIVABLE_REASON = "no transformation rule exists"
_WILDCARD_PROPERTY = "*"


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
    # Any four-digit number is allowed (`XX-0000` to `XX-9999`); the optional suffix numbers the endpoints of a
    # `multi_guarantee`.
    assert all(re.fullmatch(r"[A-Z]{2,4}-\d{4}(?:-\d+)?", guarantee.id) for guarantee in guarantees)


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


def test_detects_shared_properties_without_listing_all_properties():
    # Checks the overlap rules on synthetic guarantees, so the registry test below cannot pass vacuously.
    every_property = _guarantee_stub(applies_to=(_WILDCARD_PROPERTY,))
    every_property_but_mean = _guarantee_stub(applies_to=(_WILDCARD_PROPERTY,), applies_not_to=("mean",))
    mean = _guarantee_stub(applies_to=("mean",))
    std = _guarantee_stub(applies_to=("std",))

    assert _share_a_property(every_property, every_property_but_mean)
    assert not _share_a_property(every_property_but_mean, mean)
    assert _share_a_property(every_property_but_mean, std)
    assert _share_a_property(mean, mean)
    assert not _share_a_property(mean, std)


def test_guarantees_without_precondition_do_not_overlap():
    """
    A guarantee without a precondition is eligible for every request of its properties, so no other guarantee of the
    same endpoint may address any of them: both would be eligible whenever the other's precondition holds.
    """
    # TODO: Two guarantees that both have a precondition still overlap whenever both preconditions hold, which cannot be
    # checked statically. We could approximate this with a test like the bulk test cases, which evaluates the
    # preconditions of all candidates for every property request in the test scripts and asserts that at most one of
    # them is eligible.
    registry = GuaranteeRegistry()
    registry.discover_package()
    guarantees_per_endpoint = defaultdict(list)
    for entry in registry.all():
        guarantees_per_endpoint[entry.api_endpoint].append(entry)

    overlaps = [
        (first.id, second.id)
        for entries in guarantees_per_endpoint.values()
        for first, second in itertools.combinations(entries, 2)
        if (first.precondition is None or second.precondition is None) and _share_a_property(first, second)
    ]

    assert overlaps == list(), f"These guarantees are eligible for the same requests: {overlaps}"


def _share_a_property(first: Guarantee, second: Guarantee) -> bool:
    """Tests whether some property is addressed by both guarantees, which needs no list of all properties."""
    first_excluded = set(first.applies_not_to or ())
    second_excluded = set(second.applies_not_to or ())
    first_is_wildcard = _WILDCARD_PROPERTY in first.applies_to
    second_is_wildcard = _WILDCARD_PROPERTY in second.applies_to
    if first_is_wildcard and second_is_wildcard:
        # Two complements of finite sets always intersect.
        return True
    if first_is_wildcard:
        return not set(second.applies_to) - second_excluded <= first_excluded
    if second_is_wildcard:
        return not set(first.applies_to) - first_excluded <= second_excluded
    shares_a_property = len((set(first.applies_to) - first_excluded) & (set(second.applies_to) - second_excluded)) > 0
    return shares_a_property


def _guarantee_stub(*, applies_to: tuple[str, ...], applies_not_to: tuple[str, ...] | None = None) -> Guarantee:
    stub = Guarantee(
        id="TEST-G-0006",
        name="guarantee_stub",
        api_endpoint="test.transform",
        applies_to=applies_to,
        applies_not_to=applies_not_to,
        calculator=inline_guarantee,
    )
    return stub
