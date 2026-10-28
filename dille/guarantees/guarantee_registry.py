from dille.definitions.definition_registry import DefinitionRegistry
from dille.guarantees.decorators import get_guarantees_from_object
from dille.guarantees.guarantee import Guarantee
import dille.guarantees.definitions


class GuaranteeRegistry(DefinitionRegistry[Guarantee]):
    _definition_name = "guarantee"

    def __init__(self):
        super().__init__(default_package=dille.guarantees.definitions)

    def _get_definitions_from_object(self, obj) -> tuple[Guarantee, ...] | None:
        return get_guarantees_from_object(obj)
