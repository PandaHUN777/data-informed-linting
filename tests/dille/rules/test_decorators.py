from typing import Type, cast

from astroid import nodes, parse

from dille.astroid_tools.kwargs.node_kwarg_resolver import NodeKwargResolver
from dille.base.checker_state import CheckerState
from dille.rules.dataframe_rule import dataframe_rule
from dille.rules.evaluator import RuleEvaluationContext
from dille.rules.rule import Rule
from dille.tracing.call_tracer import CallTracer
from dille.tracing.data_tracer import DataTracer
from dille.tracing.property_resolver import PropertyResolver


class FakeKwargs:
    def __init__(self, values: dict[str, nodes.NodeNG]):
        self._values = values

    def get(self, parameter: str) -> nodes.NodeNG:
        return self._values[parameter]


class FakePropertyResolver:
    def get_property(self, node: nodes.NodeNG, property: str, prop_type: Type):
        assert property == "columns"
        assert isinstance(node, nodes.Const)
        return {"first": ["a", "b"], "second": ["c"]}[node.value]


def _context() -> RuleEvaluationContext:
    expression = parse("function()").body[0]
    assert isinstance(expression, nodes.Expr)
    call_node = expression.value
    assert isinstance(call_node, nodes.Call)
    rule = Rule(id="TEST-1", name="test", api_endpoint="test", evaluator=lambda _: True)
    state = CheckerState()
    state.property_resolver = cast(PropertyResolver, FakePropertyResolver())
    state.call_tracer = cast(CallTracer, None)
    state.data_tracer = cast(DataTracer, None)
    state.node_kwarg_resolver = cast(NodeKwargResolver, FakeKwargResolver())
    return RuleEvaluationContext(
        state=state,
        call_node=call_node,
        rule=rule,
    )


class FakeKwargResolver:
    def get(self, node: nodes.Call):
        return FakeKwargs({"X": nodes.Const("first"), "y": nodes.Const("second")})


def test_dataframe_rule_evaluates_all_dataframes_and_columns():
    visited: list[str] = []

    @dataframe_rule()
    def check_column(data_argument: nodes.NodeNG, column: str, context: RuleEvaluationContext) -> bool:
        visited.append(column)
        return True

    assert check_column(data_parameter=["X", "y"], context=_context())
    assert visited == ["a", "b", "c"]


def test_dataframe_rule_propagates_boolean_failure():
    @dataframe_rule()
    def check_column(data_argument: nodes.NodeNG, column: str, context: RuleEvaluationContext) -> bool:
        return column != "b"

    assert not check_column(data_parameter="X", context=_context())


def test_dataframe_rule_resets_carried_state_between_evaluations():
    received_states: list[int | None] = list()

    @dataframe_rule(count=None)
    def check_column(
        data_argument: nodes.NodeNG, column: str, context: RuleEvaluationContext, count: int | None
    ) -> tuple[bool, int]:
        received_states.append(count)
        new_count = 1 if count is None else count + 1
        return True, new_count

    assert check_column(data_parameter="X", context=_context())
    assert check_column(data_parameter="X", context=_context())
    # Each evaluation starts from the decorator's initial value, rather than the state of the previous evaluation.
    assert received_states == [None, 1, None, 1]
