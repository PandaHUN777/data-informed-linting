"""Shared setup of the tests of the `index_lineage` and `index_name` guarantees of the different libraries."""

from dille.guarantees.calculators.index_lineage import IndexLineage, SubsetOf
from tests.dille.guarantees.guarantee_test_util import FitArgumentTestCase

MIXED = "mixed_dataset_with_missing_values"
NUMERIC = "numeric_uniform_dataset"
LABELS = "binary_labels"
IMBALANCED = "imbalanced_binary_labels"
RECORDS = "keyed_records"
# The number of rows of the datasets above.
ROWS = 10000


class IndexLineageTestCase(FitArgumentTestCase):
    """Walks statements that turn the columns `x1`, `x2`, `x3`, and `color` of a dataset into the fitted `X`."""

    def walk_statements(self, statements: str, *, data: str = MIXED, labels: str = LABELS) -> None:
        self.walk_body(f'X = data[["x1", "x2", "x3", "color"]]\n{statements}\ny = labels["y"]', data=data, labels=labels)

    def lineage(self, parameter: str = "X") -> IndexLineage:
        lineage = self.fit_property(parameter, "index_lineage")
        return lineage

    def assert_subset(self, lineage: IndexLineage, *, origin_snippet: str, parent: IndexLineage) -> None:
        assert isinstance(lineage, SubsetOf), lineage
        assert origin_snippet in lineage.origin.node.as_string(), lineage.origin
        assert lineage.parent == parent
