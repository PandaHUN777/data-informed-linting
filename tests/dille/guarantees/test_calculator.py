from unittest.mock import Mock

import astroid
import astroid.nodes as nodes
import pytest

from dille.base.checker_state import CheckerState
from dille.guarantees.calculator import GuaranteeCalculator, GuaranteeCalculatorError, GuaranteeRequest
from dille.guarantees.guarantee import Guarantee, GuaranteeMethod, GuaranteePrecondition
from dille.guarantees.guarantee_registry import GuaranteeRegistry
from dille.guarantees.non_derivable_guarantee import GuaranteeNotDerivableError, NonDerivableGuarantee, calculate_not_derivable
from dille.util.invocation_counter import GUARANTEE_INVOCATION, InvocationCounter

API_ENDPOINT = "example.transform"
PROPERTY_NAME = "mean"
CALL_SOURCE = "transform(values)"
NOT_DERIVABLE_REASON = "no transformation rule exists"


def _guarantee(guarantee_id: str, calculator: GuaranteeMethod, precondition: GuaranteePrecondition | None) -> Guarantee:
    guarantee = Guarantee(
        id=guarantee_id,
        name=f"test {guarantee_id}",
        api_endpoint=API_ENDPOINT,
        applies_to=(PROPERTY_NAME,),
        tags=set(),
        calculator=calculator,
        precondition=precondition,
    )
    return guarantee


def _non_derivable_guarantee(guarantee_id: str) -> NonDerivableGuarantee:
    guarantee = NonDerivableGuarantee(
        id=guarantee_id,
        name=f"test {guarantee_id}",
        api_endpoint=API_ENDPOINT,
        applies_to=(PROPERTY_NAME,),
        tags=set(),
        calculator=calculate_not_derivable,
        reason=NOT_DERIVABLE_REASON,
    )
    return guarantee


def _build_state(guarantees: list[Guarantee], resolved_endpoint: str | None) -> CheckerState:
    registry = GuaranteeRegistry()
    registry.add_many(guarantees)
    state = CheckerState()
    state.call_name_resolver = Mock()
    state.call_name_resolver.resolve.return_value = resolved_endpoint
    state.guarantee_registry = registry
    state.invocation_counter = InvocationCounter()
    return state


def _call_request(state: CheckerState) -> GuaranteeRequest:
    call = astroid.extract_node(CALL_SOURCE)
    assert isinstance(call, nodes.Call)
    request = GuaranteeRequest(
        state=state,
        node=call,
        property_name=PROPERTY_NAME,
        output_idx=None,
        target_column=None,
    )
    return request


def test_calculate_runs_only_the_unique_applicable_guarantee():
    rejected_calculator = Mock(return_value="rejected")
    selected_calculator = Mock(return_value=42)
    guarantees = [
        _guarantee(guarantee_id="rejected", calculator=rejected_calculator, precondition=Mock(return_value=False)),
        _guarantee(guarantee_id="selected", calculator=selected_calculator, precondition=Mock(return_value=True)),
    ]
    state = _build_state(guarantees, resolved_endpoint=API_ENDPOINT)
    request = _call_request(state)

    assert GuaranteeCalculator(state).calculate(request) == 42
    rejected_calculator.assert_not_called()
    selected_calculator.assert_called_once()


@pytest.mark.parametrize(
    ("eligibility", "match_count", "candidate_ids"),
    [
        (dict(), 0, "none"),
        (dict(rejected=False), 0, "none"),
        (dict(first=True, second=True), 2, "first, second"),
        (dict(first=True, rejected=False, second=True), 2, "first, second"),
    ],
)
def test_calculate_raises_calculation_error_without_a_unique_applicable_guarantee(
    eligibility: dict[str, bool], match_count: int, candidate_ids: str
):
    calculators = {guarantee_id: Mock() for guarantee_id in eligibility}
    guarantees = [
        _guarantee(
            guarantee_id=guarantee_id,
            calculator=calculators[guarantee_id],
            precondition=Mock(return_value=is_eligible),
        )
        for guarantee_id, is_eligible in eligibility.items()
    ]
    state = _build_state(guarantees, resolved_endpoint=API_ENDPOINT)
    request = _call_request(state)

    with pytest.raises(GuaranteeCalculatorError) as raised:
        GuaranteeCalculator(state).calculate(request)

    error_message = str(raised.value)
    assert f"`{CALL_SOURCE}`" in error_message
    assert f"'property_name': '{PROPERTY_NAME}'" in error_message
    cause = raised.value.__cause__
    assert isinstance(cause, ValueError)
    # The endpoint is only known after resolving the call, so the cause is the only place that reports it.
    assert f"for '{API_ENDPOINT}' and property '{PROPERTY_NAME}'" in str(cause)
    assert f"found {match_count} (candidates: {candidate_ids})" in str(cause)
    for calculator in calculators.values():
        calculator.assert_not_called()


def test_calculate_raises_calculation_error_when_call_endpoint_is_unresolved():
    calculator = Mock(return_value=42)
    guarantees = [_guarantee(guarantee_id="selected", calculator=calculator, precondition=None)]
    state = _build_state(guarantees, resolved_endpoint=None)
    request = _call_request(state)

    with pytest.raises(GuaranteeCalculatorError) as raised:
        GuaranteeCalculator(state).calculate(request)

    assert isinstance(raised.value.__cause__, TypeError)
    calculator.assert_not_called()


def test_calculate_wraps_exceptions_raised_by_the_selected_guarantee():
    failure = RuntimeError("calculation failed")
    guarantees = [_guarantee(guarantee_id="failing", calculator=Mock(side_effect=failure), precondition=None)]
    state = _build_state(guarantees, resolved_endpoint=API_ENDPOINT)
    request = _call_request(state)

    with pytest.raises(GuaranteeCalculatorError) as raised:
        GuaranteeCalculator(state).calculate(request)

    assert raised.value.__cause__ is failure


def test_calculate_raises_not_derivable_error_for_the_unique_applicable_non_derivable_guarantee():
    state = _build_state([_non_derivable_guarantee(guarantee_id="never")], resolved_endpoint=API_ENDPOINT)
    request = _call_request(state)

    with pytest.raises(GuaranteeCalculatorError) as raised:
        GuaranteeCalculator(state).calculate(request)

    cause = raised.value.__cause__
    assert isinstance(cause, GuaranteeNotDerivableError)
    assert cause.guarantee_id == "never"
    assert cause.api_endpoint == API_ENDPOINT
    assert cause.property_name == PROPERTY_NAME
    assert cause.reason == NOT_DERIVABLE_REASON
    assert f"`{CALL_SOURCE}`" in str(cause)


def test_calculate_rejects_non_derivable_guarantee_that_overlaps_an_applicable_guarantee():
    calculator = Mock(return_value=42)
    guarantees = [
        _guarantee(guarantee_id="derivable", calculator=calculator, precondition=None),
        _non_derivable_guarantee(guarantee_id="never"),
    ]
    state = _build_state(guarantees, resolved_endpoint=API_ENDPOINT)
    request = _call_request(state)

    with pytest.raises(GuaranteeCalculatorError) as raised:
        GuaranteeCalculator(state).calculate(request)

    cause = raised.value.__cause__
    assert isinstance(cause, ValueError)
    assert "found 2 (candidates: derivable, never)" in str(cause)
    calculator.assert_not_called()


def test_calculation_error_reports_the_request():
    state = _build_state(list(), resolved_endpoint=API_ENDPOINT)
    request = _call_request(state)

    error = GuaranteeCalculatorError(None, request)  # type: ignore

    assert f"`{CALL_SOURCE}`" in str(error)
    assert f"'property_name': '{PROPERTY_NAME}'" in str(error)


def test_calculate_counts_invocations_of_the_selected_guarantee_without_error():
    guarantees = [
        _guarantee(guarantee_id="rejected", calculator=Mock(return_value=0), precondition=Mock(return_value=False)),
        _guarantee(guarantee_id="selected", calculator=Mock(return_value=42), precondition=None),
    ]
    state = _build_state(guarantees, resolved_endpoint=API_ENDPOINT)
    calculator = GuaranteeCalculator(state)

    calculator.calculate(_call_request(state))
    calculator.calculate(_call_request(state))

    counts = state.invocation_counter.to_dict()
    assert counts == {GUARANTEE_INVOCATION: {"selected": dict(failed_with_error=0, no_error=2)}}


def test_calculate_counts_invocations_of_the_selected_guarantee_that_raise_an_error():
    failure = RuntimeError("calculation failed")
    guarantees = [_guarantee(guarantee_id="failing", calculator=Mock(side_effect=failure), precondition=None)]
    state = _build_state(guarantees, resolved_endpoint=API_ENDPOINT)

    with pytest.raises(GuaranteeCalculatorError):
        GuaranteeCalculator(state).calculate(_call_request(state))

    counts = state.invocation_counter.to_dict()
    assert counts == {GUARANTEE_INVOCATION: {"failing": dict(failed_with_error=1, no_error=0)}}


def test_calculate_does_not_count_invocations_without_a_unique_applicable_guarantee():
    guarantees = [
        _guarantee(guarantee_id="first", calculator=Mock(), precondition=None),
        _guarantee(guarantee_id="second", calculator=Mock(), precondition=None),
    ]
    state = _build_state(guarantees, resolved_endpoint=API_ENDPOINT)

    with pytest.raises(GuaranteeCalculatorError):
        GuaranteeCalculator(state).calculate(_call_request(state))

    assert state.invocation_counter.to_dict() == dict()
