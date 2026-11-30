import logging
from pathlib import Path

import pandas as pd

from dille.base.config_loading import DatasetApiConflictCheckerConfig
from dille.data_loading.base_pandas_loader import BasePandasReadCSVPropertyCalculator
from dille.data_loading.csv_loaders.parsing_options import get_parsing_options
from dille.guarantees.calculator import GuaranteeCalculationContext

logger = logging.getLogger(__name__)


class SampledDatasetCalculator(BasePandasReadCSVPropertyCalculator):
    KEY = "sampled_dataset"

    def __init__(self, config: DatasetApiConflictCheckerConfig, random_state: int | None = None):
        super().__init__(config)
        self._random_state = random_state

    def _pandas_read_csv(self, context: GuaranteeCalculationContext) -> pd.DataFrame:
        kwargs = context.state.node_kwarg_resolver.get(context.node)
        filepath = kwargs.get_const(keyword="filepath_or_buffer")
        filepath = Path(filepath).absolute()
        self._csv_filename = str(filepath)

        parsing_options = get_parsing_options(kwargs)
        df = pd.read_csv(filepath, **parsing_options)
        df = df.sample(n=self._config.sample_size, replace=False, random_state=self._random_state)

        return df
