from dataclasses import dataclass
from typing import NoReturn

from dille.astroid_tools.astroid_exception import DilleAstroidNodeException
from dille.guarantees.calculator import GuaranteeCalculationContext
from dille.guarantees.guarantee import Guarantee
from dille.util.check_type import check_type


@dataclass(frozen=True, kw_only=True)
class NonDerivableGuarantee(Guarantee):
    """
    Registers that a property cannot be derived through an API operation, because no well-defined
    transformation rule exists for it (e.g., correlations after imputing missing values). It is selected
    like any other guarantee, but its calculator raises `GuaranteeNotDerivableError` instead of calculating.
    """

    reason: str

    def __post_init__(self) -> None:
        if len(self.reason.strip()) == 0:
            raise ValueError(f"Non-derivable guarantee {self.id} must state a reason.")

    def __str__(self) -> str:
        description = f"{self.api_endpoint} ({self.id}): not derivable ({self.name})"
        return description


class GuaranteeNotDerivableError(DilleAstroidNodeException):
    """
    Raised when a requested property cannot be derived through an API operation, because no well-defined
    transformation rule exists for it, or because deriving it would require an overhaul of the framework (e.g.,
    tracking individual rows, whereas properties summarize columns). Unlike a request without an applicable
    guarantee, implementing a new guarantee cannot resolve this, so analyses can exclude it from guarantee extension
    recommendations.
    Like any other calculation failure, it reaches callers as the cause of a `GuaranteeCalculationError`.
    """

    def __init__(self, context: GuaranteeCalculationContext, *, reason: str) -> None:
        self.guarantee_id = context.guarantee.id
        self.api_endpoint = context.guarantee.api_endpoint
        self.property_name = context.property_name
        self.reason = reason
        super().__init__(
            reason,
            guarantee_id=context.guarantee.id,
            api_endpoint=context.guarantee.api_endpoint,
            property_name=context.property_name,
            target_column=context.target_column,
            node=context.node,
        )


def calculate_not_derivable(context: GuaranteeCalculationContext) -> NoReturn:
    """The calculator of every `NonDerivableGuarantee`: selecting one means the property cannot be derived."""
    guarantee = check_type(context.guarantee, NonDerivableGuarantee)
    raise GuaranteeNotDerivableError(context, reason=guarantee.reason)
