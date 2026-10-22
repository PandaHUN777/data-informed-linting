from typing import Any

import astroid.nodes as nodes

from dille.guarantees.calculator import GuaranteeCalculationContext


def inherit_property(context: GuaranteeCalculationContext, *, data_parameter: str) -> Any:
    kwargs = context.state.node_kwarg_resolver.get(context.node)
    inherited_from = kwargs.get(data_parameter)
    if not isinstance(inherited_from, nodes.NodeNG):
        raise TypeError("inherited_form should be a NodeNG object")
    prop = context.state.property_resolver.get_properties(
        node=inherited_from, properties=context.property_name, column_name=context.target_column
    )
    return prop


def not_implemented_stub(context: GuaranteeCalculationContext) -> Any:
    raise NotImplementedError("not_implemented_stub")
