from typing import Any

import astroid.nodes as nodes

from dille.exceptions.dille_not_implemented import DilleNotImplementedError
from dille.guarantees.calculator import GuaranteeCalculationContext


def inherit_property(context: GuaranteeCalculationContext, from_input: str) -> Any:
    inherited_from = context.kwargs.get(from_input)
    if not isinstance(inherited_from, nodes.NodeNG):
        raise ValueError("inherited_form should be a NodeNG object")
    prop = context.property_resolver.get_properties(
        node=inherited_from, properties=context.property_name, column_name=context.target_column
    )
    return prop


def not_implemented_stub(context: GuaranteeCalculationContext) -> Any:
    raise DilleNotImplementedError("not_implemented_stub")
