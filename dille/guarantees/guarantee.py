from dataclasses import dataclass
from typing import Optional, Any
from collections.abc import Sequence

from dille.definitions.definition import Definition
from dille.definitions.prerequisites.parameter_prerequisite import (
    ConstructorParameterPrerequisite,
    CallParameterPrerequisite,
)


from dille.exceptions.dille_exception import DilleException


@dataclass(frozen=True, kw_only=True)
class Guarantee(Definition, ConstructorParameterPrerequisite, CallParameterPrerequisite):
    applies_to: Sequence[str]
    applies_not_to: Optional[Sequence[str]] = None
    calculator: Optional[str] = None
    value: Optional[Any] = None
    description: Optional[str] = None

    def __post_init__(self):
        if self.calculator is None and self.value is None:
            raise DilleException("Must define either calculator or value")
        if self.calculator is not None and self.value is not None:
            raise DilleException("Cannot define both value and calculator")

    def __str__(self):
        return f"{self.get_full_endpoint()} ({self.id}): {self.calculator or self.value}"
