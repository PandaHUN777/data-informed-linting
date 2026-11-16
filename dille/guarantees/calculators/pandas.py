from dille.guarantees.calculator import GuaranteeCalculationContext


# TODO: This calculator is specific to `pandas.to_numeric`. Move it to its guarantee definitions in
# `dille.guarantees.definitions.pandas.to_numeric`, as the calculators package is meant for reusable calculators.
def no_hasna_when_input_is_valid(context: GuaranteeCalculationContext) -> bool:
    """Returns false when the input data is not completely parseable to a number."""
    kwargs = context.state.node_kwarg_resolver.get(context.node)
    series = kwargs.get_node(keyword="arg")
    is_parseable_to_numeric = context.state.property_resolver.get_property(node=series, property="is_parseable_to_numeric")
    has_na = not is_parseable_to_numeric
    return has_na
