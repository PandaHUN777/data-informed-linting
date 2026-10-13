import logging
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import astroid.nodes as nodes

from dille.base.config_loading import DatasetApiConflictCheckerConfig
from dille.dastroid.call_name_resolver import CallNameResolver
from dille.dastroid.kwargs.enriched_kwargs import (
    EnrichedKwargs,
    build_enriched_kwargs_from_call,
    build_enriched_kwargs_from_subscript,
)
from dille.guarantees.guarantee import Guarantee
from dille.guarantees.guarantee_registry import GuaranteeRegistry
from dille.tracing.call_tracer import CallTracer
from dille.tracing.data_tracer import DataTracer

if TYPE_CHECKING:
    from dille.tracing.property_resolver import PropertyResolver

logger = logging.getLogger(__name__)


class GuaranteeSelectionError(RuntimeError):
    """Raised when a request does not resolve to exactly one guarantee."""


@dataclass(kw_only=True, frozen=True)
class GuaranteeRequest:
    """A request for a property on a particular dataset or dataframe column."""

    node: nodes.Call | nodes.Subscript
    property_resolver: "PropertyResolver"
    property_name: str
    output_idx: int | None
    target_column: str | None
    config: DatasetApiConflictCheckerConfig

    def __post_init__(self):
        if self.output_idx is not None and self.output_idx < -1:
            raise ValueError("output_idx must be -1 or greater")

    def __str__(self):
        return f"{self.node} for property '{self.property_name}' " f"(idx={self.output_idx}, col={self.target_column})"


@dataclass(kw_only=True, frozen=True)
class GuaranteeCalculationContext(GuaranteeRequest):
    """The request enriched with the objects needed to evaluate a guarantee."""

    call_tracer: CallTracer
    data_tracer: DataTracer
    guarantee: Guarantee
    kwargs: EnrichedKwargs
    name_resolver: CallNameResolver


class GuaranteeCalculator:
    def __init__(
        self,
        call_tracer: CallTracer,
        data_tracer: DataTracer,
        guarantee_registry: GuaranteeRegistry,
    ):
        self._call_tracer = call_tracer
        self._data_tracer = data_tracer
        self._guarantee_registry = guarantee_registry
        self._name_resolver = CallNameResolver(data_tracer)

    def calculate(self, request: GuaranteeRequest) -> Any:
        if isinstance(request.node, nodes.Call):
            api_endpoint = self._name_resolver.resolve(request.node)
            if not isinstance(api_endpoint, str):
                raise GuaranteeSelectionError(f"Could not resolve API endpoint for call: {request.node}")
            kwargs = build_enriched_kwargs_from_call(request.node, self._data_tracer)
        elif isinstance(request.node, nodes.Subscript):
            api_endpoint = "dille.guarantees.subscript"
            kwargs = build_enriched_kwargs_from_subscript(request.node, self._data_tracer)
        else:
            raise TypeError(f"Unsupported guarantee request node: {type(request.node).__name__}")

        candidates = self._find_guarantees(api_endpoint, request.property_name)
        eligible = []
        for guarantee in candidates:
            context = self._build_context(guarantee, request, kwargs)
            if guarantee.precondition is None or guarantee.precondition(context):
                eligible.append((guarantee, context))

        guarantee, context = _select_single_guarantee(eligible, api_endpoint, request.property_name)
        return guarantee.calculator(context)

    def _find_guarantees(self, api_endpoint: str, property_name: str) -> list[Guarantee]:
        return [
            guarantee
            for guarantee in self._guarantee_registry.for_endpoint(api_endpoint)
            if ("*" in guarantee.applies_to or property_name in guarantee.applies_to)
            and (guarantee.applies_not_to is None or property_name not in guarantee.applies_not_to)
        ]

    def _build_context(
        self, guarantee: Guarantee, request: GuaranteeRequest, kwargs: EnrichedKwargs
    ) -> GuaranteeCalculationContext:
        return GuaranteeCalculationContext(
            node=request.node,
            property_resolver=request.property_resolver,
            property_name=request.property_name,
            output_idx=request.output_idx,
            target_column=request.target_column,
            config=request.config,
            call_tracer=self._call_tracer,
            data_tracer=self._data_tracer,
            guarantee=guarantee,
            kwargs=kwargs,
            name_resolver=self._name_resolver,
        )


def _select_single_guarantee(
    eligible: Sequence[tuple[Guarantee, GuaranteeCalculationContext]],
    api_endpoint: str,
    property_name: str,
) -> tuple[Guarantee, GuaranteeCalculationContext]:
    if len(eligible) != 1:
        candidate_ids = ", ".join(guarantee.id for guarantee, _ in eligible) or "none"
        raise GuaranteeSelectionError(
            f"Expected exactly one guarantee for '{api_endpoint}' and property "
            f"'{property_name}', found {len(eligible)} (candidates: {candidate_ids})"
        )
    return eligible[0]
