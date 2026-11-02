from __future__ import annotations

from collections.abc import Sequence
from typing import Iterable, Tuple, TypeVar

from dille.guarantees.guarantee import Guarantee, GuaranteeMethod, GuaranteePrecondition

_GUARANTEE_ATTR = "__dille_guarantee_meta"
F = TypeVar("F", bound=GuaranteeMethod)


def _tattoo_calculator_with_guarantees(func, guarantee: Guarantee | Iterable[Guarantee]):
    if isinstance(guarantee, Guarantee):
        guarantee = (guarantee,)
    else:
        guarantee = tuple(guarantee)
    setattr(func, _GUARANTEE_ATTR, guarantee)


def get_guarantees_from_object(func) -> Tuple[Guarantee, ...] | None:
    guarantees = getattr(func, _GUARANTEE_ATTR, None)
    return guarantees


def guarantee(
    *,
    guarantee_id: str,
    api_endpoint: str,
    applies_to: Sequence[str],
    applies_not_to: Sequence[str] | None = None,
    precondition: GuaranteePrecondition | None = None,
    tags: Sequence[str] | None = None,
):
    """Register a property guarantee and its optional applicability predicate."""

    def __guarantee_wrapper(func: F) -> F:
        definition = Guarantee(
            id=guarantee_id,
            name=func.__name__,
            api_endpoint=api_endpoint,
            applies_to=tuple(applies_to),
            applies_not_to=None if applies_not_to is None else tuple(applies_not_to),
            tags=set(tags or ()),
            calculator=func,
            precondition=precondition,
        )
        _tattoo_calculator_with_guarantees(func, definition)
        return func

    return __guarantee_wrapper


def multi_guarantee(
    *,
    guarantee_id: str,
    api_endpoints: Sequence[str],
    applies_to: Sequence[str],
    applies_not_to: Sequence[str] | None = None,
    precondition: GuaranteePrecondition | None = None,
    tags: Sequence[str] | None = None,
):
    """Register a guarantee against multiple equivalent API endpoint names."""

    def __multi_guarantee_wrapper(func: F) -> F:
        new_guarantees = []
        for index, api_endpoint in enumerate(api_endpoints, start=1):
            new_guarantee = Guarantee(
                id=f"{guarantee_id}-{index}",
                name=func.__name__,
                api_endpoint=api_endpoint,
                applies_to=tuple(applies_to),
                applies_not_to=None if applies_not_to is None else tuple(applies_not_to),
                tags=set(tags or ()),
                calculator=func,
                precondition=precondition,
            )
            new_guarantees.append(new_guarantee)
        _tattoo_calculator_with_guarantees(func, new_guarantees)
        return func

    return __multi_guarantee_wrapper
