import dille.rules.definitions
from dille.definitions.definition_registry import DefinitionRegistry
from dille.rules.decorators import get_rules_from_object
from dille.rules.rule import Rule


class RuleRegistry(DefinitionRegistry[Rule]):
    _definition_name = "rule"

    def __init__(self):
        super().__init__(default_package=dille.rules.definitions)

    def _get_definitions_from_object(self, obj) -> tuple[Rule, ...] | None:
        return get_rules_from_object(obj)
