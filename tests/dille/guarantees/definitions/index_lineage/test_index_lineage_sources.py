"""Specifications of the guarantees that create row labels: file readers and the pandas constructors."""

from textwrap import dedent

import pandas

from dille.guarantees.calculators.index_lineage import NoLabels, Range, SameAs, SubsetOf, Unknown
from dille.guarantees.guarantee_not_implemented_error import GuaranteeNotImplementedError
from tests.dille.guarantees.guarantee_test_util import FitArgumentTestCase, assert_caused_by, load
from tests.resources.resource_management import get_dataset_path

_MIXED = "mixed_dataset_with_missing_values"
_LABELS = "binary_labels"
_RECORDS = "keyed_records"


class TestFileReaderIndex(FitArgumentTestCase):
    def _walk_reader(self, arguments: str) -> None:
        source = dedent(f"""
            import pandas
            import sklearn.linear_model
            X = pandas.read_csv(r"{get_dataset_path(_RECORDS)}"{arguments})
            y = X["weight"]
            model = sklearn.linear_model.LogisticRegression()
            _ = model.fit(X, y)
            """)
        self.walk_script(source)

    def test_reads_a_default_index(self):
        self._walk_reader("")
        assert self.fit_property("X", "index_lineage") == Range(length=len(load(_RECORDS)))
        assert self.fit_property("X", "index_name") is None
        self._walk_reader(", index_col=False")
        assert self.fit_property("X", "index_lineage") == Range(length=len(load(_RECORDS)))

    def test_reads_a_unique_key_as_a_label_set_of_its_own(self):
        expected = pandas.read_csv(get_dataset_path(_RECORDS), index_col="id")
        assert expected.index.is_unique
        for arguments in [', index_col="id"', ', index_col=["id"]', ", index_col=0"]:
            self._walk_reader(arguments)
            lineage = self.fit_property("X", "index_lineage")
            assert isinstance(lineage, SameAs), arguments
            assert "read_csv" in lineage.origin.node.as_string(), arguments
            assert self.fit_property("X", "index_name") == expected.index.name == "id", arguments

    def test_reads_a_duplicated_key_as_unknown_labels(self):
        self._walk_reader(', index_col="key"')
        assert not pandas.read_csv(get_dataset_path(_RECORDS), index_col="key").index.is_unique
        assert self.fit_property("X", "index_lineage") == Unknown()
        assert self.fit_property("X", "index_name") == "key"

    def test_rejects_unresolved_keys(self):
        # The joint uniqueness of several keys is not known.
        self._walk_reader(', index_col=["id", "group"]')
        assert_caused_by(lambda: self.fit_property("X", "index_lineage"), GuaranteeNotImplementedError)
        # A reader of chunks is not a frame.
        self._walk_reader(", chunksize=10")
        assert self.fit_property("X", "index_lineage") == Unknown()


class TestConstructorIndex(FitArgumentTestCase):
    def _walk(self, body: str) -> None:
        self.walk_body(body, data=_MIXED, labels=_LABELS)

    def test_gives_arrays_and_literals_a_default_index(self):
        row_count = len(load(_MIXED))
        cases = [
            ("A = numpy.array(X)\nX = pandas.DataFrame(A)", Range(length=row_count)),
            ('A = numpy.array(X)\nX = pandas.DataFrame(A, columns=["a", "b"])', Range(length=row_count)),
            ('X = pandas.DataFrame({"a": [1, 2, 3], "b": [4, 5, 6]})', Range(length=3)),
            ("X = pandas.DataFrame([[1, 2], [3, 4]])", Range(length=2)),
            ("X = pandas.Series([1, 2, 3, 4])", Range(length=4)),
            ("X = pandas.DataFrame(X, index=[0, 1, 2])", Range(length=3)),
        ]
        for statements, expected in cases:
            self._walk(f'X = data[["x1", "x2"]]\n{statements}\ny = labels["y"]')
            assert self.fit_property("X", "index_lineage") == expected, statements
            assert self.fit_property("X", "index_name") is None, statements

    def test_keeps_the_labels_of_data_with_labels_and_of_an_index_argument(self):
        cases = [
            "X = pandas.DataFrame(X)",
            "X = pandas.DataFrame(X, columns=['x1'])",
            "A = numpy.array(X)\nX = pandas.DataFrame(A, index=X.index)",
            "S = X['x1']\nX = pandas.Series(S)",
        ]
        for statements in cases:
            self._walk(f'X = data[["x1", "x2"]]\nX = X.dropna()\n{statements}\ny = labels["y"]')
            lineage = self.fit_property("X", "index_lineage")
            assert isinstance(lineage, SubsetOf), statements
            assert "dropna" in lineage.origin.node.as_string(), statements

    def test_identifies_unique_literal_labels_by_their_constructor(self):
        self._walk('X = pandas.DataFrame({"a": [1, 2]}, index=["p", "q"])\ny = labels["y"]')
        lineage = self.fit_property("X", "index_lineage")
        assert isinstance(lineage, SameAs)
        assert "DataFrame" in lineage.origin.node.as_string()
        self._walk('X = pandas.DataFrame({"a": [1, 2]}, index=["p", "p"])\ny = labels["y"]')
        assert self.fit_property("X", "index_lineage") == Unknown()

    def test_describes_arrays_as_rows_without_labels(self):
        self._walk('X = data[["x1", "x2"]]\nX = numpy.array(X)\ny = labels["y"]')
        assert self.fit_property("X", "index_lineage") == NoLabels()
