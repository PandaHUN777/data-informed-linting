"""
Implements the supported contracts for the sklearn.svc library.
"""

import astroid

from dille.checkers.data_context import DatasetTracker
from dille.checkers.api_contracts.simple_rules import scale_is_equal, range_is_equal
from dille.checkers.api_contracts.util import evaluate_preconditions
from dille.util.astroid_utils import build_kwargs
from dille.checkers.api_contracts.types import ContractResult


def sklearn_svm_SVC_fit(call_node: astroid.Call, context: DatasetTracker) -> ContractResult:
    # TODO: There has to be a better way than this. This is unmaintainable.
    keys = ["X", "y", "sample_weight"]
    kwargs = build_kwargs(call_node, keys)
    dataset_name = kwargs["X"]
    preconditions = [range_is_equal, scale_is_equal]
    res = evaluate_preconditions(preconditions, dataset_name, context)
    return res
