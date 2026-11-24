"""
Specifications of the index of the frames that `pandas.read_csv` reads, which the shadow calculator calculates from the
loaded dataset (PRC-0001).
"""

from collections.abc import Callable
from pathlib import Path
from textwrap import dedent
from unittest.mock import patch

import pandas
import pytest

from dille.data_loading.csv_loaders.complete_dataset import CompleteDatasetCalculator
from dille.guarantees.calculator import GuaranteeCalculationContext
from dille.guarantees.calculators.index_lineage import Range, Unknown
from dille.guarantees.guarantee_not_implemented_error import GuaranteeNotImplementedError
from tests.dille.guarantees.guarantee_test_util import FitArgumentTestCase, assert_caused_by, load
from tests.dille.guarantees.index_lineage_test_util import RECORDS
from tests.resources.resource_management import get_dataset_path


def _read_as(
    path: Path, *, loaded: pandas.DataFrame
) -> Callable[[CompleteDatasetCalculator, GuaranteeCalculationContext], pandas.DataFrame]:
    """Replaces the reading of the complete loader, which ignores `index_col`, by one that returns `loaded`."""

    def read(loader: CompleteDatasetCalculator, context: GuaranteeCalculationContext) -> pandas.DataFrame:
        loader._csv_filename = str(path)
        return loaded

    return read


class TestFileReaderIndex(FitArgumentTestCase):
    def _walk_reader(self, arguments: str) -> None:
        source = dedent(f"""
            import pandas
            import sklearn.linear_model
            X = pandas.read_csv(r"{get_dataset_path(RECORDS)}"{arguments})
            y = X["weight"]
            model = sklearn.linear_model.LogisticRegression()
            _ = model.fit(X, y)
            """)
        self.walk_script(source)

    @pytest.mark.parametrize("arguments", ["", ", index_col=False", ", index_col=None"])
    def test_reads_a_default_index(self, arguments: str):
        self._walk_reader(arguments)
        assert self.fit_property("X", "index_lineage") == Range(length=len(load(RECORDS)))
        assert self.fit_property("X", "index_name") is None

    def test_describes_the_index_of_the_loaded_dataset(self):
        # The loaded dataset is assumed to respect `index_col`, which the complete loader does not do yet.
        path = get_dataset_path(RECORDS)
        loaded = pandas.read_csv(path, index_col="id")
        with patch.object(CompleteDatasetCalculator, "_pandas_read_csv", _read_as(path, loaded=loaded)):
            self._walk_reader(', index_col="id"')
            assert self.fit_property("X", "index_lineage") == Unknown()
            assert self.fit_property("X", "index_name") == "id"

    def test_does_not_support_a_multi_index(self):
        path = get_dataset_path(RECORDS)
        loaded = pandas.read_csv(path, index_col=["id", "group"])
        with patch.object(CompleteDatasetCalculator, "_pandas_read_csv", _read_as(path, loaded=loaded)):
            self._walk_reader(', index_col=["id", "group"]')
            assert self.fit_property("X", "index_lineage") == Unknown()
            assert_caused_by(lambda: self.fit_property("X", "index_name"), GuaranteeNotImplementedError)
