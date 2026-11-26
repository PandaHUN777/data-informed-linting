import importlib
import logging
import pkgutil
from abc import ABC, abstractmethod
from types import ModuleType
from typing import Any, Collection, Iterable, Optional

from dille.definitions.definition import Definition

logger = logging.getLogger(__name__)


class DefinitionRegistry[TDefinition: Definition](ABC):
    _definition_name: str = "definition"

    def __init__(self, default_package: ModuleType | str):
        self._default_package = default_package
        self._registry: dict[Any, TDefinition] = dict()

    def add_many(self, definitions: Iterable[TDefinition]) -> None:
        for definition in definitions:
            self.add_definition(definition)

    def inject(self, definitions: Iterable[TDefinition | Any]) -> None:
        """Add definitions supplied directly by a caller."""
        for definition_or_object in definitions:
            if isinstance(definition_or_object, Definition):
                self.add_definition(definition_or_object)  # type: ignore
                continue
            definitions_from_object = self._get_definitions_from_object(definition_or_object)
            if definitions_from_object is None:
                raise TypeError(f"Object does not define a {self._definition_name}: {definition_or_object!r}")
            self.add_many(definitions_from_object)

    def add_definition(self, definition: TDefinition) -> None:
        definition_id = definition.id
        if definition_id in self._registry:
            raise ValueError(f"Duplicate {self._definition_name} ID: {definition_id}")
        self._registry[definition_id] = definition

    def discover_many_packages(self, packages: Collection[ModuleType] | Collection[str]) -> None:
        for package in packages:
            self._discover_package(package)
        logger.info(f"Loaded {len(self._registry)} {self._definition_name}s from {len(packages)} packages: {packages}.")

    def discover_package(self, package: Optional[ModuleType | str] = None) -> None:
        if package is None:
            package = self._default_package
        self._discover_package(package)
        logger.info(f"Loaded {len(self._registry)} {self._definition_name}s from package '{package}'.")

    def _discover_package(self, package: ModuleType | str) -> None:
        if isinstance(package, str):
            package = importlib.import_module(package)
        self._collect_from_module(package)
        if hasattr(package, "__path__"):
            for _, module_name, _ in pkgutil.walk_packages(package.__path__, package.__name__ + "."):
                self._collect_from_module(importlib.import_module(module_name))

    def _collect_from_module(self, module: ModuleType) -> None:
        module_name = module.__name__
        for _, obj in module.__dict__.items():
            obj_module = getattr(obj, "__module__", None)
            if obj_module != module_name:
                continue
            definitions = self._get_definitions_from_object(obj)
            if definitions is not None:
                self.add_many(definitions)

    @abstractmethod
    def _get_definitions_from_object(self, obj: Any) -> tuple[TDefinition, ...] | None: ...

    def for_endpoint(self, api_endpoint: str) -> list[TDefinition]:
        endpoints = [definition for definition in self._registry.values() if definition.api_endpoint == api_endpoint]
        return endpoints

    def prune(
        self,
        include_prefixes: Optional[Collection[str]] = None,
        include_tags: Optional[Collection[str]] = None,
        exclude_tags: Optional[Collection[str]] = None,
    ) -> None:
        kept = self.select(include_prefixes, include_tags, exclude_tags)
        self._registry.clear()
        self.add_many(kept)
        logger.info(f"Pruned {self._definition_name}s, {len(self._registry)} {self._definition_name}s were kept.")

    def select(
        self,
        include_prefixes: Optional[Collection[str]] = None,
        include_tags: Optional[Collection[str]] = None,
        exclude_tags: Optional[Collection[str]] = None,
    ) -> list[TDefinition]:
        selected = list()
        inc_prefixes = tuple() if include_prefixes is None else tuple(include_prefixes)
        inc_tags = set() if include_tags is None else set(include_tags)
        exc_tags = set() if exclude_tags is None else set(exclude_tags)

        for rule_id, meta in self._registry.items():
            if inc_prefixes and not rule_id.startswith(inc_prefixes):
                continue
            if inc_tags and not inc_tags.issubset(meta.tags):
                continue
            if exc_tags and (exc_tags & meta.tags):
                continue
            selected.append(meta)

        return selected

    def all(self) -> list[TDefinition]:
        return list(self._registry.values())
