from dataclasses import dataclass, field
import importlib
import inspect
import pkgutil
from types import ModuleType
from typing import Callable, Optional, Sequence, Iterable


@dataclass
class Rule:
    id: str
    name: str
    api_endpoint: str
    evaluator: Callable[..., bool]
    tags: set[str] = field(default_factory=set)
    is_depricated: bool = False
    description: Optional[str] = None


RULE_ATTR = "__dille_rule_meta"


def _tattoo_evaluator_with_rules(func, rule: Rule | list[Rule]):
    if isinstance(rule, Rule):
        rule = [rule]
    setattr(func, RULE_ATTR, rule)


def rule(
    *,
    rule_id: str,
    api_endpoint: str,
    tags: Optional[Sequence[str]] = None
):
    """Stateless decorator used across any number of rule files."""
    def decorator(func: Callable[..., bool]):
        rule_tags = set() if tags is None else set(tags)
        new_rule = Rule(
            id=rule_id,
            name=func.__name__,
            api_endpoint=api_endpoint,
            evaluator=func,
            tags=rule_tags,
            # Extracting the description from the doc is a lot cleaner
            # than grabbing it from a string parameter.
            # TODO: We might want to remove parameter info etc. using regex.
            description=func.__doc__
        )
        _tattoo_evaluator_with_rules(func, new_rule)
        return func
    return decorator


def multi_rule(
    *,
    rule_id: str,
    api: str,
    endpoints: Iterable[str],
    tags: Optional[Sequence[str]] = None
):
    """Stateless decorator used across any number of rule files."""
    def decorator(func: Callable[..., bool]):
        rule_tags = set() if tags is None else set(tags)
        new_rules = list()
        for idx, endpoint in enumerate(endpoints, start=1):
            rule_endpoint = ".".join((api, endpoint))
            new_rule = Rule(
                id=f'{rule_id}-{idx}',
                name=func.__name__,
                api_endpoint=rule_endpoint,
                evaluator=func,
                tags=rule_tags,
                description=func.__doc__
            )
            new_rules.append(new_rule)
        _tattoo_evaluator_with_rules(func, new_rules)
        return func
    return decorator


class RuleRegistry:
    def __init__(self):
        self._rules: dict[str, Rule] = dict()

    def add_rules(self, rule_objs: Iterable[Rule]):
        for rule_obj in rule_objs:
            self.add_rule(rule_obj)

    def add_rule(self, rule_obj: Rule):
        if rule_obj.id in self._rules:
            raise ValueError(f"Duplicate rule ID: {rule_obj.id}")
        self._rules[rule_obj.id] = rule_obj

    def discover_many_packages(self, packages: list[ModuleType | str]):
        for package in packages:
            self._discover_package(package)

    def discover_package(self, package: Optional[ModuleType | str] = None):
        """Automatically imports all submodules in a package and collects rules."""
        if package is None:
            import dille.rules.definitions
            package = dille.rules.definitions
        self._discover_package(package)

    def _discover_package(self, package: ModuleType | str):
        if isinstance(package, str):
            package = importlib.import_module(package)
        self._collect_from_module(package)
        if hasattr(package, "__path__"):
            for _, mod_name, _ in pkgutil.walk_packages(package.__path__, package.__name__ + "."):
                submodule = importlib.import_module(mod_name)
                self._collect_from_module(submodule)

    def _collect_from_module(self, module: ModuleType):
        """Scans a single imported module for @rule decorated functions."""
        for _, obj in inspect.getmembers(module, inspect.isfunction):
            meta = getattr(obj, RULE_ATTR, None)
            if meta is not None:
                self.add_rules(meta)

    def select(self, include_prefixes=None, include_tags=None, exclude_tags=None) -> list[Rule]:
        selected = list()
        inc_prefixes = tuple() if include_prefixes is None else tuple(include_prefixes)
        inc_tags = set() if include_tags is None else set(include_tags)
        exc_tags = set() if exclude_tags is None else set(exclude_tags)

        for rule_id, meta in self._rules.items():
            if inc_prefixes and not rule_id.startswith(inc_prefixes):
                continue
            if inc_tags and not inc_tags.issubset(meta.tags):
                continue
            if exc_tags and (exc_tags & meta.tags):
                continue
            selected.append(meta)

        return selected
