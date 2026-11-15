from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Iterable, Optional, Tuple, TypeAlias

from dille.exceptions.decorator import raise_as
from dille.guarantees.guarantee import Guarantee, GuaranteeMethod, GuaranteePrecondition
from dille.guarantees.non_derivable_guarantee import NonDerivableGuarantee, calculate_not_derivable

_GUARANTEE_ATTR = "__dille_guarantee_meta"
NON_DERIVABLE_TAG = "non-derivable"
_NonDerivablePlaceholder: TypeAlias = Callable[[], None]


class GuaranteePreconditionError(Exception):
    """
    Raised when an error occurs while evaluating the precondition of a guarantee`.
    """


class GuaranteeCalculationError(Exception):
    """
    Raised when an error occurs while calculating the value of a guarantee.
    """


def guarantee[F: GuaranteeMethod](
    *,
    guarantee_id: str,
    api_endpoint: str,
    applies_to: Sequence[str],
    applies_not_to: Optional[Sequence[str]] = None,
    precondition: Optional[GuaranteePrecondition] = None,
    tags: Optional[Sequence[str]] = None,
):
    """Register a property guarantee and its optional applicability predicate."""

    def __guarantee_wrapper(func: F) -> F:
        definition = _build_guarantee(
            func,
            guarantee_id=guarantee_id,
            api_endpoint=api_endpoint,
            applies_to=applies_to,
            applies_not_to=applies_not_to,
            precondition=precondition,
            tags=tags,
        )
        _tattoo_calculator_with_guarantees(func, definition)
        return func

    return __guarantee_wrapper


def multi_guarantee[F: GuaranteeMethod](
    *,
    guarantee_id: str,
    api_endpoints: Sequence[str],
    applies_to: Sequence[str],
    applies_not_to: Optional[Sequence[str]] = None,
    precondition: Optional[GuaranteePrecondition] = None,
    tags: Optional[Sequence[str]] = None,
):
    """Register a guarantee against multiple equivalent API endpoint names."""

    def __multi_guarantee_wrapper(func: F) -> F:
        new_guarantees = []
        for index, api_endpoint in enumerate(api_endpoints, start=1):
            new_guarantee = _build_guarantee(
                func,
                guarantee_id=f"{guarantee_id}-{index}",
                api_endpoint=api_endpoint,
                applies_to=applies_to,
                applies_not_to=applies_not_to,
                precondition=precondition,
                tags=tags,
            )
            new_guarantees.append(new_guarantee)
        _tattoo_calculator_with_guarantees(func, new_guarantees)
        return func

    return __multi_guarantee_wrapper


def _build_guarantee(
    func,
    *,
    guarantee_id: str,
    api_endpoint: str,
    applies_to: Sequence[str],
    applies_not_to: Sequence[str] | None,
    precondition: GuaranteePrecondition | None,
    tags: Sequence[str] | None,
) -> Guarantee:
    """Factory method for creating new guarantees."""
    new_guarantee = Guarantee(
        id=guarantee_id,
        name=func.__name__,
        api_endpoint=api_endpoint,
        applies_to=tuple(applies_to),
        applies_not_to=None if applies_not_to is None else tuple(applies_not_to),
        tags=set(tags or ()),
        # The precondition and calculator methods are decorated with custom exception
        # types to make them trivial to identify and differentiate.
        calculator=raise_as(GuaranteeCalculationError)(func=func),
        precondition=raise_as(GuaranteePreconditionError)(func=precondition) if precondition is not None else None,
    )
    return new_guarantee


def non_derivable_guarantee(
    *,
    guarantee_id: str,
    api_endpoint: str,
    applies_to: Sequence[str],
    reason: str,
    applies_not_to: Optional[Sequence[str]] = None,
    precondition: Optional[GuaranteePrecondition] = None,
    tags: Optional[Sequence[str]] = None,
):
    """
    Register that the properties in `applies_to` cannot be derived through `api_endpoint` (when the
    precondition holds), because no well-defined transformation rule exists. Requesting such a property
    raises `GuaranteeNotDerivableError` with `reason`. The decorated function only names the entry, as
    its body is never executed. Every non-derivable guarantee is tagged with `NON_DERIVABLE_TAG`.
    """

    def __non_derivable_guarantee_wrapper(func: _NonDerivablePlaceholder) -> _NonDerivablePlaceholder:
        definition = _build_non_derivable_guarantee(
            func,
            guarantee_id=guarantee_id,
            api_endpoint=api_endpoint,
            applies_to=applies_to,
            reason=reason,
            applies_not_to=applies_not_to,
            precondition=precondition,
            tags=tags,
        )
        _tattoo_calculator_with_guarantees(func, definition)
        return func

    return __non_derivable_guarantee_wrapper


def multi_non_derivable_guarantee(
    *,
    guarantee_id: str,
    api_endpoints: Sequence[str],
    applies_to: Sequence[str],
    reason: str,
    applies_not_to: Optional[Sequence[str]] = None,
    precondition: Optional[GuaranteePrecondition] = None,
    tags: Optional[Sequence[str]] = None,
):
    """Register a non-derivable guarantee against multiple equivalent API endpoint names."""

    def __multi_non_derivable_guarantee_wrapper(func: _NonDerivablePlaceholder) -> _NonDerivablePlaceholder:
        new_guarantees = [
            _build_non_derivable_guarantee(
                func,
                guarantee_id=f"{guarantee_id}-{index}",
                api_endpoint=api_endpoint,
                applies_to=applies_to,
                reason=reason,
                applies_not_to=applies_not_to,
                precondition=precondition,
                tags=tags,
            )
            for index, api_endpoint in enumerate(api_endpoints, start=1)
        ]
        _tattoo_calculator_with_guarantees(func, new_guarantees)
        return func

    return __multi_non_derivable_guarantee_wrapper


def _build_non_derivable_guarantee(
    func: _NonDerivablePlaceholder,
    *,
    guarantee_id: str,
    api_endpoint: str,
    applies_to: Sequence[str],
    reason: str,
    applies_not_to: Sequence[str] | None,
    precondition: GuaranteePrecondition | None,
    tags: Sequence[str] | None,
) -> NonDerivableGuarantee:
    """Factory method for creating new non-derivable guarantees."""
    # We inject a special tag for non-derivable guarantees, making it possible to
    # filter them without any enforcing any boilerplace tags.
    tags_ = set() if tags is None else set(tags)
    tags_.add(NON_DERIVABLE_TAG)
    definition = NonDerivableGuarantee(
        id=guarantee_id,
        name=func.__name__,
        api_endpoint=api_endpoint,
        applies_to=tuple(applies_to),
        applies_not_to=None if applies_not_to is None else tuple(applies_not_to),
        tags=tags_,
        calculator=calculate_not_derivable,
        precondition=raise_as(GuaranteePreconditionError)(func=precondition) if precondition is not None else None,
        reason=reason,
    )
    return definition


def get_guarantees_from_object(func) -> Tuple[Guarantee, ...] | None:
    guarantees = getattr(func, _GUARANTEE_ATTR, None)
    return guarantees


def _tattoo_calculator_with_guarantees(func, guarantee: Guarantee | Iterable[Guarantee]):
    if isinstance(guarantee, Guarantee):
        guarantee = (guarantee,)
    else:
        guarantee = tuple(guarantee)
    setattr(func, _GUARANTEE_ATTR, guarantee)
