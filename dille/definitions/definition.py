from dataclasses import dataclass, field


@dataclass(frozen=True, kw_only=True)
class Definition:
    id: str
    api_endpoint: str
    tags: set[str] = field(default_factory=set)
