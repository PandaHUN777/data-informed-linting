from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, TypeAlias

if TYPE_CHECKING:
    from dille.guarantees.calculator import GuaranteeCalculationContext


GuaranteeMethod: TypeAlias = Callable[["GuaranteeCalculationContext"], Any]
GuaranteePrecondition: TypeAlias = Callable[["GuaranteeCalculationContext"], bool]


@dataclass(frozen=True, kw_only=True)
class Guarantee:
    id: str
    name: str
    api_endpoint: str
    applies_to: Sequence[str]
    tags: set[str]
    calculator: GuaranteeMethod
    applies_not_to: Sequence[str] | None = None
    precondition: GuaranteePrecondition | None = None

    def __str__(self):
        return f"{self.api_endpoint} ({self.id}): {self.calculator.__name__}"
