"""Reusable checks for sklearn cross-validation usage."""

from typing import Collection

import astroid.nodes as nodes
from astroid.util import safe_infer

from dille.astroid_tools.types import AstroidName
from dille.rules.evaluator import RuleEvaluationContext
from dille.astroid_tools.kwargs.enriched_kwargs import build_enriched_kwargs

CROSS_VALIDATION_ENDPOINTS = {
    "sklearn.model_selection.cross_val_score",
    "sklearn.model_selection.cross_validate",
    "sklearn.model_selection.cross_val_predict",
    "sklearn.model_selection.learning_curve",
    "sklearn.model_selection.validation_curve",
    "sklearn.model_selection.permutation_test_score",
}

CROSS_VALIDATION_SPLITTER_ENDPOINTS = {
    "sklearn.model_selection.KFold",
    "sklearn.model_selection.ShuffleSplit",
    "sklearn.model_selection.StratifiedKFold",
    "sklearn.model_selection.StratifiedShuffleSplit",
    "sklearn.model_selection.GroupKFold",
    "sklearn.model_selection.GroupShuffleSplit",
    "sklearn.model_selection.StratifiedGroupKFold",
    "sklearn.model_selection.LeaveOneOut",
    "sklearn.model_selection.LeavePOut",
    "sklearn.model_selection.LeaveOneGroupOut",
    "sklearn.model_selection.LeavePGroupsOut",
    "sklearn.model_selection.TimeSeriesSplit",
    "sklearn.model_selection.PredefinedSplit",
    "sklearn.model_selection.RepeatedKFold",
    "sklearn.model_selection.RepeatedStratifiedKFold",
}

GRID_SEARCH_ENDPOINTS = {
    "sklearn.model_selection.GridSearchCV",
    "sklearn.model_selection.RandomizedSearchCV",
}


def use_cross_validation(
    context: RuleEvaluationContext,
    *,
    cross_validation_endpoints: Collection[str] = CROSS_VALIDATION_ENDPOINTS,
    cross_validation_splitter_endpoints: Collection[str] = CROSS_VALIDATION_SPLITTER_ENDPOINTS,
    grid_search_endpoints: Collection[str] = GRID_SEARCH_ENDPOINTS,
) -> bool:
    """Check whether the fitted estimator is also evaluated through sklearn cross-validation."""
    evaluator = CrossValidationFinder(
        context,
        cross_validation_endpoints,
        cross_validation_splitter_endpoints,
        grid_search_endpoints
    )
    uses_cv = evaluator.evaluate()
    return uses_cv


class CrossValidationFinder:
    def __init__(
        self,
        context: RuleEvaluationContext,
        cross_validation_endpoints: Collection[str],
        cross_validation_splitter_endpoints: Collection[str],
        grid_search_endpoints: Collection[str]
    ) -> None:
        self._context = context

        self._cross_validation_endpoints = cross_validation_endpoints
        self._cross_validation_splitter_endpoints = cross_validation_splitter_endpoints
        self._grid_search_endpoints = grid_search_endpoints

        self._known_endpoints = (*cross_validation_endpoints, *cross_validation_splitter_endpoints, *grid_search_endpoints)
        self._endpoints_by_name = {endpoint.rsplit(".", 1)[-1]: endpoint for endpoint in self._known_endpoints}

    def evaluate(self) -> bool:
        """Check whether the fitted estimator is also evaluated through sklearn cross-validation."""

        module = self._context.call_node.root()
        if self._uses_manual_cross_validation():
            return True

        fit_receiver = self._fit_receiver()
        canonical_fit_receiver = self._context.state.data_tracer.resolve_to_canonical_name_node(fit_receiver)

        has_validation_call = self._uses_cross_validation_endpoint(module, canonical_fit_receiver)
        if has_validation_call:
            return True
        has_fitted_grid_search = self._uses_fitted_grid_search(module, canonical_fit_receiver)
        return has_fitted_grid_search

    def _uses_cross_validation_endpoint(
        self,
        module: nodes.Module,
        canonical_fit_receiver: AstroidName,
    ) -> bool:
        relevant_calls = self._get_relevant_calls(module)
        for call, endpoint in relevant_calls:
            if endpoint not in self._cross_validation_endpoints:
                continue
            estimator = self._estimator_argument(call)
            if estimator is not None and self._canonical_estimator(estimator) is canonical_fit_receiver:
                return True
        return False

    def _uses_fitted_grid_search(
        self,
        module: nodes.Module,
        canonical_fit_receiver: nodes.NodeNG,
    ) -> bool:
        relevant_calls = self._get_relevant_calls(module)
        for call, endpoint in relevant_calls:
            if endpoint not in self._grid_search_endpoints:
                continue
            if not self._grid_search_is_fitted(call, module):
                continue
            estimator = self._estimator_argument(call)
            if estimator is not None and self._canonical_estimator(estimator) is canonical_fit_receiver:
                return True
        return False

    def _get_endpoint(self, call: nodes.Call) -> str | None:
        """Resolve a call using the checker resolver, supporting statically inferred aliases."""
        endpoint = self._context.state.call_name_resolver.resolve(call)
        if endpoint in self._known_endpoints or (isinstance(endpoint, str) and endpoint.endswith((".fit", ".split"))):
            return endpoint
        inferred_function = safe_infer(call.func)
        if inferred_function is None:
            return None
        if not hasattr(inferred_function, "qname"):
            raise TypeError("expected object with `qname` attribute, received", type(inferred_function))
        qname = inferred_function.qname()  # type: ignore
        if qname is None or not qname.startswith("sklearn.model_selection."):
            return None
        endpoint_name = qname.rsplit(".", 1)[-1]
        canonical_endpoint = self._endpoints_by_name.get(endpoint_name)
        return canonical_endpoint

    def _grid_search_is_fitted(
        self,
        search_call: nodes.Call,
        module: nodes.Module,
    ) -> bool:
        search_target = _assigned_search_target(search_call)
        relevant_calls = self._get_relevant_calls(module)
        for call, endpoint in relevant_calls:
            if not endpoint.endswith(".fit"):
                continue
            fit_function = call.func
            if not isinstance(fit_function, nodes.Attribute) or fit_function.attrname != "fit":
                continue
            receiver = fit_function.expr
            if receiver is search_call:
                return True
            if search_target is not None:
                if not isinstance(receiver, AstroidName):
                    raise TypeError("Expected AstroidName, received", type(receiver))
                canonical_receiver = self._context.state.data_tracer.resolve_to_canonical_name_node(receiver)
                canonical_target = self._context.state.data_tracer.resolve_to_canonical_name_node(search_target)
                if canonical_receiver is canonical_target:
                    return True
        return False

    def _uses_manual_cross_validation(self) -> bool:
        current: nodes.NodeNG | None = self._context.call_node
        while current is not None:
            if isinstance(current, nodes.For) and self._is_splitter_iteration(current):
                return True
            current = current.parent
        return False

    def _is_splitter_iteration(self, loop: nodes.For) -> bool:
        split_call = loop.iter
        if isinstance(split_call, AstroidName):
            split_call_key = self._context.state.data_tracer.get_singular_key(split_call)
            if not self._context.state.data_tracer.trace_exists(split_call_key):
                return False
            split_call = self._context.state.data_tracer.resolve_to_assigned_value_node(split_call)
        if not isinstance(split_call, nodes.Call) or not isinstance(split_call.func, nodes.Attribute):
            # All known splitters are calls, and all known splitters are calls to attributes of an object (e.g., `splitter.split(X)`).
            return False
        if split_call.func.attrname != "split":
            # TODO: This should be generalized in the future.
            return False
        splitter = split_call.func.expr
        if isinstance(splitter, nodes.Call):
            splitter_constructor = splitter
        elif isinstance(splitter, AstroidName):
            splitter_key = self._context.state.data_tracer.get_singular_key(splitter)
            if not self._context.state.data_tracer.trace_exists(splitter_key):
                return False
            splitter_constructor = self._context.state.data_tracer.resolve_to_assigned_value_node(splitter)
        else:
            return False
        if not isinstance(splitter_constructor, nodes.Call):
            return False
        endpoint = self._get_endpoint(splitter_constructor) in self._cross_validation_splitter_endpoints
        return endpoint

    def _fit_receiver(self) -> AstroidName:
        fit_function = self._context.call_node.func
        if not isinstance(fit_function, nodes.Attribute):
            # We expect the evaluated method to be a call to an estimator object,
            # like `clf.fit()`, which is standard in sklearn; hence, if it's not
            # an attribute, it's not such a call.
            raise TypeError("Expected nodes.Attribute, received", type(fit_function))
        receiver = fit_function.expr
        if not isinstance(receiver, AstroidName):
            raise TypeError("Expected AstroidName, recieved", type(receiver))
        return receiver

    def _canonical_estimator(self, estimator: nodes.NodeNG) -> nodes.NodeNG:
        if isinstance(estimator, AstroidName):
            canonical_estimator = self._context.state.data_tracer.resolve_to_canonical_name_node(estimator)
            return canonical_estimator
        return estimator

    def _estimator_argument(self, call: nodes.Call) -> nodes.NodeNG | None:
        kwargs = build_enriched_kwargs(call, self._context.state, set_defaults=False)
        if kwargs.has('estimator'):
            estimator = kwargs.get('estimator')
            return estimator
        return None  # No statically explicit estimator argument is available.

    def _get_relevant_calls(self, module: nodes.Module) -> tuple[tuple[nodes.Call, str], ...]:
        """Cache sklearn validation-related calls and their resolved endpoints per module."""
        relevant_calls = tuple(
            (call, endpoint)
            for call in module.nodes_of_class(nodes.Call)
            if (endpoint := self._get_endpoint(call)) is not None
            and (endpoint in self._known_endpoints or endpoint.endswith((".fit", ".split")))
        )
        return relevant_calls


def _assigned_search_target(search_call: nodes.Call) -> nodes.AssignName | None:
    assignment = search_call.parent
    if isinstance(assignment, nodes.Assign) and len(assignment.targets) == 1:
        target = assignment.targets[0]
        if not isinstance(target, nodes.AssignName):
            raise TypeError("Expected nodes.AssignName, received", type(target))
        return target
    if isinstance(assignment, nodes.AnnAssign):
        if not isinstance(assignment.target, nodes.AssignName):
            raise TypeError("Expected nodes.AssignName, received", type(assignment.target))
        return assignment.target
    return None
