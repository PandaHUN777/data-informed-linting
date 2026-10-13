from dataclasses import dataclass, field
from typing import Callable, Optional


@dataclass
class Rule:
    id: str
    name: str
    api_endpoint: str
    evaluator: Callable[..., bool]
    tags: set[str] = field(default_factory=set)
    is_depricated: bool = False
    description: Optional[str] = None
