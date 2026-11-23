"""
Specifications of the index of the frames that `pandas.read_csv` reads, which the shadow calculator calculates from the
loaded dataset (PRC-0001).
"""

from textwrap import dedent

import pytest

from dille.guarantees.calculators.index_lineage import Range, Unknown
from dille.guarantees.guarantee_not_implemented_error import GuaranteeNotImplementedError
from tests.dille.guarantees.guarantee_test_util import FitArgumentTestCase, assert_caused_by, load
from tests.dille.guarantees.index_lineage_test_util import RECORDS
from tests.resources.resource_management import get_dataset_path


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

    @pytest.mark.parametrize("arguments", [', index_col="id"', ', index_col=["id", "group"]', ", index_col=0"])
    def test_does_not_track_an_index_that_the_loaders_ignore(self, arguments: str):
        # The data loaders read the file with a default index, rather than with the columns that `index_col` names.
        self._walk_reader(arguments)
        assert self.fit_property("X", "index_lineage") == Unknown()
        assert_caused_by(lambda: self.fit_property("X", "index_name"), GuaranteeNotImplementedError)
