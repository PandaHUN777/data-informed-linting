import importlib
import inspect
import logging
import pkgutil
from types import ModuleType
from typing import Iterable, Optional

from dille.rules.decorators import get_rules_from_object
from dille.rules.rule import Rule

logger = logging.getLogger(__name__)


class RuleRegistry:
    def __init__(self):
        self._rules: dict[str, Rule] = dict()

    def add_many_rules(self, rule_objs: Iterable[Rule]):
        for rule_obj in rule_objs:
            self.add_rule(rule_obj)

    def add_rule(self, rule_obj: Rule):
        if rule_obj.id in self._rules:
            raise ValueError(f"Duplicate rule ID: {rule_obj.id}")
        self._rules[rule_obj.id] = rule_obj

    def discover_many_packages(self, packages: list[ModuleType] | list[str]):
        for package in packages:
            self._discover_package(package)
        logger.info(f"Loaded {len(self._rules)} rules from {len(packages)} packages: {packages}.")

    def discover_package(self, package: Optional[ModuleType | str] = None):
        """Automatically imports all submodules in a package and collects rules."""
        if package is None:
            import dille.rules.definitions

            package = dille.rules.definitions
        self._discover_package(package)
        logger.info(f"Loaded {len(self._rules)} rules from package '{package}'.")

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
            rules = get_rules_from_object(obj)
            if rules is not None:
                self.add_many_rules(rules)

    def for_endpoint(self, api_endpoint: str) -> list[Rule]:
        return [rule for rule in self._rules.values() if rule.api_endpoint == api_endpoint]

    def prune(self, include_prefixes=None, include_tags=None, exclude_tags=None) -> None:
        kept = self.select(include_prefixes, include_tags, exclude_tags)
        self._rules.clear()
        self.add_many_rules(kept)
        logger.info(f"Pruned rules, {len(self._rules)} rules were kept.")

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

    def all(self) -> list[Rule]:
        return list(self._rules.values())
