import pytest
from typing import cast
from unittest.mock import Mock

import astroid.nodes as nodes
import astroid

import dille.guarantees.calculator as calculator_module
from dille.guarantees.calculator import (
    GuaranteeCalculationContext,
    GuaranteeCalculator,
    GuaranteeRequest,
    GuaranteeSelectionError,
    _select_single_guarantee,
)
from dille.guarantees.guarantee import Guarantee
from dille.guarantees.guarantee_registry import GuaranteeRegistry
from dille.base.dataset_api_conflict_checker_config import DatasetApiConflictCheckerConfig
from dille.base.checker_state import CheckerState


def _eligible(guarantee_id: str):
    guarantee = Guarantee(
        id=guarantee_id,
        name='test',
        api_endpoint="example.transform",
        applies_to=("mean",),
        tags=set(),
        calculator=lambda _: 0,
    )
    return guarantee, cast(GuaranteeCalculationContext, object())


def test_select_single_guarantee_returns_the_only_match():
    selected = _eligible("mean-is-zero")

    assert _select_single_guarantee([selected], "example.transform", "mean") is selected


@pytest.mark.parametrize(
    ("guarantees", "match_count", "candidate_ids"),
    [
        ([], 0, "none"),
        ([_eligible("first"), _eligible("second")], 2, "first, second"),
    ],
)
def test_select_single_guarantee_raises_for_non_unique_match(guarantees: list[Guarantee], match_count: int, candidate_ids: str):
    with pytest.raises(
        GuaranteeSelectionError,
        match=rf"example\.transform.*mean.*found {match_count}.*{candidate_ids}",
    ):
        _select_single_guarantee(guarantees, "example.transform", "mean")


def test_calculator_runs_only_the_unique_applicable_guarantee(monkeypatch):
    rejected_calculator = Mock(return_value="rejected")
    selected_calculator = Mock(return_value=42)
    rejected = Guarantee(
        id="rejected",
        name='test rejected',
        api_endpoint="example.transform",
        applies_to=("mean",),
        tags=set(),
        calculator=rejected_calculator,
        precondition=lambda _: False,
    )
    selected = Guarantee(
        id="selected",
        name='test selected',
        api_endpoint="example.transform",
        applies_to=("mean",),
        tags=set(),
        calculator=selected_calculator,
        precondition=lambda _: True,
    )
    registry = GuaranteeRegistry()
    registry.add_many_guarantees([rejected, selected])

    call = astroid.extract_node("transform(values)")
    assert isinstance(call, nodes.Call)
    state = CheckerState()
    state.config = DatasetApiConflictCheckerConfig()
    state.data_tracer = Mock()
    state.call_tracer = Mock()
    state.property_resolver = Mock()
    state.call_name_resolver = Mock()
    state.call_name_resolver.resolve.return_value = "example.transform"
    state.guarantee_registry = registry
    calculator = GuaranteeCalculator(state)
    monkeypatch.setattr(calculator_module, "build_enriched_kwargs_from_call", lambda *_: Mock())
    request = GuaranteeRequest(
        state=state,
        node=call,
        property_name="mean",
        output_idx=None,
        target_column=None,
    )

    assert calculator.calculate(request) == 42
    rejected_calculator.assert_not_called()
    selected_calculator.assert_called_once()
