from dataclasses import dataclass
from typing import Callable, Optional

from dille.definitions.definition import Definition


@dataclass(kw_only=True, frozen=True)
class Rule(Definition):
    name: str
    evaluator: Callable[..., bool]
    description: Optional[str] = None
