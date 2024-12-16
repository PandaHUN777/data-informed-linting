from collections.abc import Sequence
import pandas as pd

from dille.checkers.dataset_api_conflict import DatasetTracker
from dille.checkers.api_contracts.types import ContractResult, ContractRule, ContractStatus


def evaluate_preconditions(
    preconditions: Sequence[ContractRule, ContractResult],
    dataset: pd.DataFrame,
    context: DatasetTracker,
) -> ContractStatus:
    failed_preconditions = list()
    failed_preconditions = [
        passes_precond for passes_precond in preconditions if not passes_precond(context.get_properties_of(dataset))
    ]
    has_passed = ContractStatus.Passed if len(failed_preconditions) == 0 else ContractStatus.Failed
    return has_passed, failed_preconditions
