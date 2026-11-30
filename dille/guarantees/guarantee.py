from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, TypeAlias

from dille.definitions.definition import Definition

if TYPE_CHECKING:
    from dille.guarantees.calculator import GuaranteeCalculationContext


GuaranteeMethod: TypeAlias = Callable[["GuaranteeCalculationContext"], Any]
GuaranteePrecondition: TypeAlias = Callable[["GuaranteeCalculationContext"], bool]


@dataclass(frozen=True, kw_only=True)
class Guarantee(Definition):
    name: str
    applies_to: Sequence[str]
    calculator: GuaranteeMethod
    applies_not_to: Sequence[str] | None = None
    precondition: GuaranteePrecondition | None = None

    def __str__(self):
        return f"{self.api_endpoint} ({self.id}): {self.calculator.__name__}"
