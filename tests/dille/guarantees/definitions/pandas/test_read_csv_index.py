"""Specifications of the index of the frames that `pandas.read_csv` reads (PRC-0003)."""

from textwrap import dedent

import pandas

from dille.guarantees.calculators.index_lineage import Range, SameAs, Unknown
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

    def test_reads_a_default_index(self):
        for arguments in ["", ", index_col=False"]:
            self._walk_reader(arguments)
            assert self.fit_property("X", "index_lineage") == Range(length=len(load(RECORDS))), arguments
            assert self.fit_property("X", "index_name") is None, arguments

    def test_reads_a_unique_key_as_a_tracked_index_of_its_own(self):
        expected = pandas.read_csv(get_dataset_path(RECORDS), index_col="id")
        assert expected.index.is_unique
        for arguments in [', index_col="id"', ', index_col=["id"]', ", index_col=0"]:
            self._walk_reader(arguments)
            lineage = self.fit_property("X", "index_lineage")
            assert isinstance(lineage, SameAs), arguments
            assert "read_csv" in lineage.origin.node.as_string(), arguments
            assert self.fit_property("X", "index_name") == expected.index.name == "id", arguments

    def test_reads_a_duplicated_key_as_an_unknown_index(self):
        self._walk_reader(', index_col="key"')
        assert not pandas.read_csv(get_dataset_path(RECORDS), index_col="key").index.is_unique
        assert self.fit_property("X", "index_lineage") == Unknown()
        assert self.fit_property("X", "index_name") == "key"

    def test_does_not_resolve_several_keys(self):
        # The joint uniqueness of several keys is not known.
        self._walk_reader(', index_col=["id", "group"]')
        assert_caused_by(lambda: self.fit_property("X", "index_lineage"), GuaranteeNotImplementedError)

    def test_reads_chunks_with_an_unknown_index(self):
        # A reader of chunks is not a frame.
        self._walk_reader(", chunksize=10")
        assert self.fit_property("X", "index_lineage") == Unknown()
