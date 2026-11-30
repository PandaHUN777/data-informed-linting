import logging
import os
from pathlib import Path
from typing import Any

import pandas as pd

from dille.data_loading.base_pandas_loader import BasePandasReadCSVPropertyCalculator
from dille.data_loading.csv_loaders.parsing_options import get_parsing_options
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
            parsing_options = get_parsing_options(kwargs)
            df = _read_csv_file(filepath, parsing_options)
        except Exception:
            invocation_counter.count(DATASET_ACCESS_INVOCATION, self._csv_filename, failed_with_error=True)
            raise
        invocation_counter.count(DATASET_ACCESS_INVOCATION, self._csv_filename, failed_with_error=False)
        return df


def _read_csv_file(filepath: Path, parsing_options: dict[str, Any]) -> pd.DataFrame:
    if not os.path.exists(filepath):
        raise FileNotFoundError(f'Used CSV file could not be found: "{filepath}"')

    try:
        df = pd.read_csv(filepath, **parsing_options)
    except UnicodeDecodeError as ex:
        raise NotImplementedError("The file could not be decoded with the encoding of the reading call.") from ex

    return df
