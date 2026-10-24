import importlib
import inspect
import logging
import pkgutil
from types import ModuleType
from typing import Iterable, Optional

from dille.guarantees.decorators import get_guarantees_from_object
from dille.guarantees.guarantee import Guarantee

logger = logging.getLogger(__name__)


class GuaranteeRegistry:
    def __init__(self):
        self._guarantees: dict[str, Guarantee] = {}

    def add_many_guarantees(self, guarantees: Iterable[Guarantee]) -> None:
        for guarantee in guarantees:
            self.add_guarantee(guarantee)

    def add_guarantee(self, guarantee: Guarantee) -> None:
        if guarantee.id in self._guarantees:
            raise ValueError(f"Duplicate guarantee ID: {guarantee.id}")
        self._guarantees[guarantee.id] = guarantee

    def discover_many_packages(self, packages: list[ModuleType] | list[str]) -> None:
        for package in packages:
            self._discover_package(package)
        logger.info(f"Loaded {len(self._guarantees)} guarantees from {len(packages)} packages: {packages}.")

    def discover_package(self, package: Optional[ModuleType | str] = None) -> None:
        if package is None:
            import dille.guarantees.definitions

            package = dille.guarantees.definitions
        self._discover_package(package)
        logger.info(f"Loaded {len(self._guarantees)} guarantees from package '{package}'.")

    def _discover_package(self, package: ModuleType | str) -> None:
        if isinstance(package, str):
            package = importlib.import_module(package)
        self._collect_from_module(package)
        if hasattr(package, "__path__"):
            for _, module_name, _ in pkgutil.walk_packages(package.__path__, package.__name__ + "."):
                self._collect_from_module(importlib.import_module(module_name))

    def _collect_from_module(self, module: ModuleType) -> None:
        for _, obj in inspect.getmembers(module, inspect.isfunction):
            metadata = get_guarantees_from_object(obj)
            if metadata is not None:
                self.add_many_guarantees(metadata)

    def for_endpoint(self, api_endpoint: str) -> list[Guarantee]:
        return [guarantee for guarantee in self._guarantees.values() if guarantee.api_endpoint == api_endpoint]

    def prune(self, include_prefixes=None, include_tags=None, exclude_tags=None) -> None:
        kept = self.select(include_prefixes, include_tags, exclude_tags)
        self._guarantees.clear()
        self.add_many_guarantees(kept)
        logger.info(f"Pruned guarantees, {len(self._guarantees)} guarantees were kept.")

    def select(self, include_prefixes=None, include_tags=None, exclude_tags=None) -> list[Guarantee]:
        selected = list()
        inc_prefixes = tuple() if include_prefixes is None else tuple(include_prefixes)
        inc_tags = set() if include_tags is None else set(include_tags)
        exc_tags = set() if exclude_tags is None else set(exclude_tags)

        for rule_id, meta in self._guarantees.items():
            if inc_prefixes and not rule_id.startswith(inc_prefixes):
                continue
            if inc_tags and not inc_tags.issubset(meta.tags):
                continue
            if exc_tags and (exc_tags & meta.tags):
                continue
            selected.append(meta)

        return selected

    def all(self) -> list[Guarantee]:
        return list(self._guarantees.values())
