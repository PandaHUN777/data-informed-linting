import inspect
import re
from typing import get_type_hints

from dille.guarantees.calculator import GuaranteeCalculationContext
from dille.guarantees.decorators import guarantee
from dille.guarantees.guarantee import Guarantee
from dille.guarantees.guarantee_registry import GuaranteeRegistry


@guarantee(
    guarantee_id="TEST-G-0001",
    api_endpoint="test.transform",
    applies_to=("test_property",),
)
def inline_guarantee(context: GuaranteeCalculationContext):
    return context.property_name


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

    for guarantee in registry.all():
        if guarantee.calculator is None:
            continue
        parameters = list(inspect.signature(guarantee.calculator).parameters.values())
        assert len(parameters) == 1, "A guarantee calculator must have one context parameter."
        hints = get_type_hints(guarantee.calculator)
        assert hints[parameters[0].name] is GuaranteeCalculationContext


def test_each_endpoint_maps_to_its_registered_guarantees():
    registry = GuaranteeRegistry()
    registry.discover_package()

    for guarantee in registry.all():
        assert guarantee in registry.for_endpoint(guarantee.api_endpoint)


def test_inject_accepts_decorated_guarantee_functions():
    registry = GuaranteeRegistry()

    registry.inject((inline_guarantee,))

    assert registry.all() == [
        Guarantee(
            id="TEST-G-0001",
            name="inline_guarantee",
            api_endpoint="test.transform",
            applies_to=("test_property",),
            calculator=inline_guarantee,
        )
    ]
