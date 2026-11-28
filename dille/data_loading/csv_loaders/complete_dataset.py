import logging
import os
from pathlib import Path

import pandas as pd

from dille.data_loading.base_pandas_loader import BasePandasReadCSVPropertyCalculator
from dille.guarantees.calculator import GuaranteeCalculationContext

logger = logging.getLogger(__name__)

DATASET_ACCESS_INVOCATION = "dataset_access"


class CompleteDatasetCalculator(BasePandasReadCSVPropertyCalculator):
    KEY = "complete_dataset"

    def _pandas_read_csv(self, context: GuaranteeCalculationContext) -> pd.DataFrame:
        kwargs = context.state.node_kwarg_resolver.get(context.node)
        filepath = kwargs.get_const(keyword="filepath_or_buffer")
        filepath = Path(filepath).absolute()
        self._csv_filename = str(filepath)

        # Every attempted access is counted per file, separating accesses that failed to load the dataset.
        invocation_counter = context.state.invocation_counter
        try:
            df = _read_csv_file(filepath)
        except Exception:
            invocation_counter.count(DATASET_ACCESS_INVOCATION, self._csv_filename, failed_with_error=True)
            raise
        invocation_counter.count(DATASET_ACCESS_INVOCATION, self._csv_filename, failed_with_error=False)
        return df


def _read_csv_file(filepath: Path) -> pd.DataFrame:
    if not os.path.exists(filepath):
        raise FileNotFoundError(f'Used CSV file could not be found: "{filepath}"')

    # TODO: This only works when the csv is UTF-8 encoded. It crashes otherwise (#100).
    try:
        # We assume there's a header.
        df = pd.read_csv(filepath, header=0)
    except UnicodeDecodeError as ex:
        raise NotImplementedError("No support for files with a different encoding than UTF-8.") from ex

    return df
