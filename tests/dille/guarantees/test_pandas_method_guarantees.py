"""Specifications of the guarantees of pandas methods, compared with the values that pandas calculates."""

import math

import numpy
import pandas
import pytest

from dille.guarantees.guarantee_not_implemented_error import GuaranteeNotImplementedError
from tests.dille.guarantees.guarantee_test_util import (
    FitArgumentTestCase,
    assert_caused_by,
    assert_correlations_equal,
    assert_not_derivable,
    load,
    spearman_dict,
)

_NUMERIC = "numeric_uniform_dataset"
_MIXED = "mixed_dataset_with_missing_values"
_MISSING = "numeric_dataset_with_missing_values"
_LABELS = "binary_labels"


class _PandasTestCase(FitArgumentTestCase):
    def _walk(self, body: str, *, data: str = _NUMERIC) -> None:
        self.walk_body(body, data=data, labels=_LABELS)

    def _walk_method(self, call: str, *, columns: list[str], data: str = _NUMERIC) -> None:
        self._walk(
            f"""
            X = data[{columns!r}]
            X = X.{call}
            y = labels["y"]
            """,
            data=data,
        )


class TestResetIndexGuarantees(_PandasTestCase):
    def test_inserts_the_index_as_the_first_column(self) -> None:
        self._walk_method("reset_index()", columns=["x1", "x2"])
        expected = load(_NUMERIC)[["x1", "x2"]].reset_index()
        assert self.fit_property("X", "columns") == list(expected.columns)
        assert self.fit_property("X", "column_count") == 3
        assert self.fit_property("X", "shape") == expected.shape
        assert self.fit_property("X", "row_count") == len(expected)
        assert self.fit_property("X", "hasna", "index") is False
        assert self.fit_property("X", "nunique", "x1") == expected["x1"].nunique()
        assert self.fit_property("X", "value_counts", "x2") == expected["x2"].value_counts().to_dict()

    def test_values_of_the_index_column_need_the_index_lineage(self) -> None:
        self._walk_method("reset_index()", columns=["x1", "x2"])
        for property_name in ["nunique", "value_counts"]:
            assert_caused_by(lambda: self.fit_property("X", property_name, "index"), GuaranteeNotImplementedError)

    def test_correlations_with_the_index_column_are_not_derivable(self) -> None:
        self._walk_method("reset_index()", columns=["x1", "x2"])
        assert_not_derivable(lambda: self.fit_property("X", "spearman", "x1"), guarantee_prefix="DF-0029")

    def test_dropping_the_index_keeps_everything(self) -> None:
        self._walk_method("reset_index(drop=True)", columns=["x1", "x2"])
        assert self.fit_property("X", "columns") == ["x1", "x2"]
        assert self.fit_property("X", "shape") == (10000, 2)
        assert self.fit_property("X", "spearman", "x1")["x2"] == pytest.approx(spearman_dict(load(_NUMERIC), "x1")["x2"])

    def test_uses_level_0_when_a_column_index_exists(self) -> None:
        self._walk(
            """
            X = data[["x1", "x2"]]
            X = X.reset_index()
            X = X.reset_index()
            y = labels["y"]
            """
        )
        expected = load(_NUMERIC)[["x1", "x2"]].reset_index().reset_index()
        assert self.fit_property("X", "columns") == list(expected.columns)

    def test_uses_names(self) -> None:
        self._walk_method('reset_index(names="row")', columns=["x1"])
        assert self.fit_property("X", "columns") == ["row", "x1"]

    def test_name_of_a_named_index_needs_the_index_lineage(self) -> None:
        self._walk(
            """
            X = data[["x1", "x2", "x3"]]
            X = X.set_index("x1")
            X = X.dropna()
            X = X.reset_index()
            y = labels["y"]
            """
        )
        assert_caused_by(lambda: self.fit_property("X", "columns"), GuaranteeNotImplementedError)


class TestReplaceGuarantees(_PandasTestCase):
    @pytest.mark.parametrize(
        ("call", "arguments"),
        [
            ("replace(1.0, 100.0)", ((1.0, 100.0), dict())),
            ("replace([1.0, 2.0], 3.0)", (([1.0, 2.0], 3.0), dict())),
            ("replace([1.0, 2.0], [2.0, 1.0])", (([1.0, 2.0], [2.0, 1.0]), dict())),
            ("replace({1.0: 2.0, 2.0: 3.0})", (({1.0: 2.0, 2.0: 3.0},), dict())),
            ('replace({"x1": {1.0: 50.0}})', (({"x1": {1.0: 50.0}},), dict())),
            ("replace(1.0, numpy.nan)", ((1.0, numpy.nan), dict())),
            ("replace(numpy.nan, 0.0)", ((numpy.nan, 0.0), dict())),
        ],
    )
    def test_maps_value_counts(self, call: str, arguments: tuple) -> None:
        self._walk_method(call, columns=["x1", "x2"], data=_MISSING)
        positional, keywords = arguments
        expected = load(_MISSING)[["x1", "x2"]].replace(*positional, **keywords)
        for column in ["x1", "x2"]:
            assert self.fit_property("X", "value_counts", column) == expected[column].value_counts().to_dict(), call
            assert self.fit_property("X", "nunique", column) == expected[column].nunique(), call
            assert self.fit_property("X", "hasna", column) == expected[column].hasnans, call
        assert self.fit_property("X", "shape") == expected.shape

    def test_replaces_categories_by_missing_values(self) -> None:
        self._walk_method('replace("red", numpy.nan)', columns=["color", "size"], data=_MIXED)
        expected = load(_MIXED)[["color", "size"]].replace("red", numpy.nan)
        assert self.fit_property("X", "value_counts", "color") == expected["color"].value_counts().to_dict()
        assert self.fit_property("X", "hasna", "size") is False
        assert self.fit_property("X", "columns") == ["color", "size"]

    def test_does_not_match_booleans_with_numbers(self) -> None:
        self._walk_method("replace(True, 5.0)", columns=["x1"])
        assert self.fit_property("X", "value_counts", "x1") == load(_NUMERIC)["x1"].value_counts().to_dict()

    def test_correlations_are_not_derivable(self) -> None:
        self._walk_method("replace(1.0, 100.0)", columns=["x1", "x2"])
        assert_not_derivable(lambda: self.fit_property("X", "spearman", "x1"), guarantee_prefix="DF-0032")

    def test_rejects_regular_expressions(self) -> None:
        self._walk_method('replace("r.*", "x", regex=True)', columns=["color"], data=_MIXED)
        assert_caused_by(lambda: self.fit_property("X", "nunique", "color"), GuaranteeNotImplementedError)


class TestSampleGuarantees(_PandasTestCase):
    def test_propagates_statistics(self) -> None:
        # Design decision (sampling): the statistics are inherited as if nothing was sampled.
        self._walk_method("sample(n=5)", columns=["x1", "x2"], data=_MISSING)
        data = load(_MISSING)
        assert self.fit_property("X", "columns") == ["x1", "x2"]
        assert self.fit_property("X", "nunique", "x1") == data["x1"].nunique()
        assert self.fit_property("X", "value_counts", "x2") == data["x2"].value_counts().to_dict()
        assert self.fit_property("X", "hasna", "x1") is True
        assert self.fit_property("X", "spearman", "x1")["x2"] == pytest.approx(spearman_dict(data, "x1")["x2"])
        # The structure is derived from `n` alone, so `nunique` exceeds `row_count`.
        assert self.fit_property("X", "row_count") == 5
        assert self.fit_property("X", "nunique", "x1") > self.fit_property("X", "row_count")

    @pytest.mark.parametrize(
        ("call", "expected_shape"),
        [
            ("sample(n=100)", (100, 3)),
            ("sample(frac=0.25)", (2500, 3)),
            ("sample()", (1, 3)),
            ("sample(n=2, axis=1)", (10000, 2)),
            ("sample(frac=2.0, replace=True)", (20000, 3)),
        ],
    )
    def test_calculates_the_structure_from_explicit_arguments(self, call: str, expected_shape: tuple[int, int]) -> None:
        self._walk_method(call, columns=["x1", "x2", "x3"])
        assert self.fit_property("X", "shape") == expected_shape, call
        assert self.fit_property("X", "row_count") == expected_shape[0], call
        assert self.fit_property("X", "column_count") == expected_shape[1], call

    def test_sampling_columns_propagates_every_column(self) -> None:
        self._walk_method("sample(n=1, axis=1)", columns=["x1", "x2", "x3"])
        # Design decision (sampling): `len(columns)` differs from `column_count`.
        assert self.fit_property("X", "columns") == ["x1", "x2", "x3"]
        assert self.fit_property("X", "column_count") == 1

    def test_structure_with_a_computed_size_is_not_derivable(self) -> None:
        self._walk(
            """
            X = data[["x1", "x2"]]
            size = len(X) // 2
            X = X.sample(n=size)
            y = labels["y"]
            """
        )
        assert_not_derivable(lambda: self.fit_property("X", "row_count"), guarantee_prefix="DF-0035")
        assert self.fit_property("X", "columns") == ["x1", "x2"]


class TestAstypeGuarantees(_PandasTestCase):
    @pytest.mark.parametrize(
        ("call", "dtype"),
        [("astype(int)", int), ('astype("float32")', "float32"), ('astype("category")', "category")],
    )
    def test_casts_value_counts(self, call: str, dtype) -> None:
        self._walk_method(call, columns=["x1", "x2"], data=_NUMERIC)
        expected = load(_NUMERIC)[["x1", "x2"]].astype(dtype)
        assert self.fit_property("X", "value_counts", "x1") == expected["x1"].value_counts().to_dict(), call
        assert self.fit_property("X", "nunique", "x1") == expected["x1"].nunique(), call
        assert self.fit_property("X", "dtype", "x1") == expected["x1"].dtype.name, call
        assert self.fit_property("X", "columns") == ["x1", "x2"]
        assert self.fit_property("X", "row_count") == len(expected)

    def test_casting_to_str_removes_missing_values(self) -> None:
        self._walk_method("astype(str)", columns=["color", "size"], data=_MIXED)
        expected = load(_MIXED)["color"].astype(str)
        assert self.fit_property("X", "hasna", "color") is False
        assert self.fit_property("X", "value_counts", "color") == expected.value_counts().to_dict()
        assert "nan" in self.fit_property("X", "value_counts", "color")

    def test_casting_signed_zeros_to_str_is_not_supported(self) -> None:
        # `value_counts` counts `-0.0` as `0.0`, but `str` distinguishes them.
        self._walk_method("astype(str)", columns=["x1"])
        assert -0.0 in load(_NUMERIC)["x1"].tolist()
        assert_caused_by(lambda: self.fit_property("X", "value_counts", "x1"), GuaranteeNotImplementedError)

    def test_truncation_merges_values(self) -> None:
        self._walk_method('astype({"x1": int})', columns=["x1", "x2"], data="numeric_normal_dataset")
        expected = load("numeric_normal_dataset")["x1"].astype(int)
        assert self.fit_property("X", "nunique", "x1") == expected.nunique()
        assert self.fit_property("X", "value_counts", "x1") == expected.value_counts().to_dict()
        # `x2` is not cast.
        assert self.fit_property("X", "dtype", "x2") == "float64"
        assert_not_derivable(lambda: self.fit_property("X", "spearman", "x2"), guarantee_prefix="DF-0038")

    def test_order_preserving_casts_keep_correlations(self) -> None:
        self._walk_method("astype(int)", columns=["x1", "x2"])
        expected = spearman_dict(load(_NUMERIC)[["x1", "x2"]].astype(int), "x1")
        assert self.fit_property("X", "spearman", "x1")["x2"] == pytest.approx(expected["x2"])

    def test_correlations_of_other_casts_are_not_implemented(self) -> None:
        self._walk_method("astype(str)", columns=["x1", "x2"])
        assert_caused_by(lambda: self.fit_property("X", "spearman", "x1"), GuaranteeNotImplementedError)


class TestConvertDtypesGuarantees(_PandasTestCase):
    def test_retypes_values(self) -> None:
        self._walk_method("convert_dtypes()", columns=["x1", "x2", "color"], data=_MIXED)
        expected = load(_MIXED)[["x1", "x2", "color"]].convert_dtypes()
        for column in ["x1", "color"]:
            assert self.fit_property("X", "value_counts", column) == expected[column].value_counts().to_dict(), column
            assert self.fit_property("X", "nunique", column) == expected[column].nunique(), column
            assert self.fit_property("X", "dtype", column) == expected[column].dtype.name, column
        assert self.fit_property("X", "hasna", "x1") is True
        assert self.fit_property("X", "shape") == expected.shape
        assert self.fit_property("X", "columns") == ["x1", "x2", "color"]


class TestPopGuarantees(_PandasTestCase):
    def test_returns_the_popped_column(self) -> None:
        self._walk(
            """
            X = data[["x1", "x2"]]
            y = labels.pop("y")
            """
        )
        labels = load(_LABELS)
        assert self.fit_property("y", "columns") == ["y"]
        assert self.fit_property("y", "nunique", "y") == labels["y"].nunique()
        assert self.fit_property("y", "hasna", "y") is False
        assert self.fit_property("y", "spearman", "y") == {"y": pytest.approx(1.0)}


class TestSetIndexGuarantees(_PandasTestCase):
    def test_removes_the_key_columns(self) -> None:
        self._walk_method('set_index(["x1", "x2"])', columns=["x1", "x2", "x3", "x4"])
        assert self.fit_property("X", "columns") == ["x3", "x4"]
        assert self.fit_property("X", "column_count") == 2
        assert self.fit_property("X", "shape") == (10000, 2)
        assert self.fit_property("X", "nunique", "x3") == load(_NUMERIC)["x3"].nunique()
        assert set(self.fit_property("X", "spearman", "x3")) == {"x3", "x4"}

    def test_keeps_the_key_columns_without_drop(self) -> None:
        self._walk_method('set_index("x1", drop=False)', columns=["x1", "x2"])
        assert self.fit_property("X", "columns") == ["x1", "x2"]

    def test_rejects_absent_keys(self) -> None:
        self._walk_method('set_index("x9")', columns=["x1", "x2"])
        assert_caused_by(lambda: self.fit_property("X", "columns"), KeyError)


class TestSortValuesGuarantees(_PandasTestCase):
    def test_inherits_everything(self) -> None:
        self._walk_method('sort_values("x1")', columns=["x1", "x2"], data=_MISSING)
        data = load(_MISSING)
        assert self.fit_property("X", "columns") == ["x1", "x2"]
        assert self.fit_property("X", "shape") == (10000, 2)
        assert self.fit_property("X", "hasna", "x1") is True
        assert self.fit_property("X", "value_counts", "x2") == data["x2"].value_counts().to_dict()


class TestFilterGuarantees(_PandasTestCase):
    @pytest.mark.parametrize(
        ("call", "expected_columns"),
        [
            ('filter(items=["x3", "x1", "x9"])', ["x3", "x1"]),
            ('filter(like="1")', ["x1", "x10", "x11"]),
            ('filter(regex="^x1")', ["x1", "x10", "x11"]),
        ],
    )
    def test_keeps_matching_columns(self, call: str, expected_columns: list[str]) -> None:
        self._walk_method(call, columns=["x1", "x2", "x3", "x10", "x11"])
        expected = load(_NUMERIC)[["x1", "x2", "x3", "x10", "x11"]]
        assert self.fit_property("X", "columns") == expected.filter(**_filter_kwargs(call)).columns.tolist() == expected_columns
        assert self.fit_property("X", "shape") == (10000, len(expected_columns))
        assert self.fit_property("X", "nunique", "x1") == expected["x1"].nunique()
        assert set(self.fit_property("X", "spearman", "x1")) == set(expected_columns)

    def test_filtering_the_index_is_not_derivable(self) -> None:
        self._walk_method("filter(items=[1, 2], axis=0)", columns=["x1", "x2"])
        assert self.fit_property("X", "columns") == ["x1", "x2"]
        assert_not_derivable(lambda: self.fit_property("X", "nunique", "x1"), guarantee_prefix="DF-0055")


def _filter_kwargs(call: str) -> dict:
    if "items" in call:
        return dict(items=["x3", "x1", "x9"])
    if "like" in call:
        return dict(like="1")
    return dict(regex="^x1")


class TestInterpolateGuarantees(_PandasTestCase):
    def test_keeps_columns_and_complete_columns(self) -> None:
        self._walk_method("interpolate()", columns=["x1", "x2"], data=_MISSING)
        assert self.fit_property("X", "columns") == ["x1", "x2"]
        assert self.fit_property("X", "column_count") == 2
        assert self.fit_property("X", "nunique", "x2") == load(_MISSING)["x2"].nunique()
        assert self.fit_property("X", "hasna", "x2") is False

    def test_statistics_of_interpolated_columns_are_not_derivable(self) -> None:
        self._walk_method("interpolate()", columns=["x1", "x2"], data=_MISSING)
        for property_name in ["nunique", "value_counts", "hasna"]:
            assert_not_derivable(lambda: self.fit_property("X", property_name, "x1"), guarantee_prefix="DF-0049")
        assert_not_derivable(lambda: self.fit_property("X", "spearman", "x2"), guarantee_prefix="DF-0051")


class TestMapGuarantees(_PandasTestCase):
    @pytest.mark.parametrize("method", ["map", "applymap"])
    def test_maps_through_lambdas(self, method: str) -> None:
        self._walk_method(f"{method}(lambda value: value * 2 if value > 0 else 0)", columns=["x1", "x2"], data=_MISSING)
        expected = load(_MISSING)[["x1", "x2"]].map(lambda value: value * 2 if value > 0 else 0)
        for column in ["x1", "x2"]:
            assert self.fit_property("X", "value_counts", column) == expected[column].value_counts().to_dict(), column
            assert self.fit_property("X", "hasna", column) == expected[column].hasnans, column
        assert self.fit_property("X", "columns") == ["x1", "x2"]
        assert_not_derivable(lambda: self.fit_property("X", "spearman", "x1"), guarantee_prefix="DF-0059")

    def test_honours_na_action(self) -> None:
        self._walk_method('map(str, na_action="ignore")', columns=["color"], data=_MIXED)
        assert self.fit_property("X", "hasna", "color") is True
        self._walk_method('map(str.upper, na_action="ignore")', columns=["color"], data=_MIXED)
        expected = load(_MIXED)["color"].map(str.upper, na_action="ignore")
        assert self.fit_property("X", "value_counts", "color") == expected.value_counts().to_dict()
        self._walk_method("map(str)", columns=["color"], data=_MIXED)
        assert self.fit_property("X", "hasna", "color") is False
        expected = load(_MIXED)["color"].map(str)
        assert self.fit_property("X", "value_counts", "color") == expected.value_counts().to_dict()

    def test_maps_a_selected_column_through_a_dict(self) -> None:
        self._walk(
            """
            X = data[["x1", "color"]]
            colors = data["color"]
            y = colors.map({"red": 0, "green": 1})
            """,
            data=_MIXED,
        )
        expected = load(_MIXED)["color"].map({"red": 0, "green": 1})
        assert self.fit_property("y", "value_counts", "color") == expected.value_counts().to_dict()
        assert self.fit_property("y", "hasna", "color") is True
        assert self.fit_property("y", "nunique", "color") == 2

    def test_rejects_functions_that_are_not_statically_evaluable(self) -> None:
        self._walk_method("map(numpy.random.choice)", columns=["x1"])
        assert_caused_by(lambda: self.fit_property("X", "nunique", "x1"), GuaranteeNotImplementedError)


class TestSeriesGuarantees(_PandasTestCase):
    def test_maps_a_series(self) -> None:
        self._walk(
            """
            X = data[["x1"]]
            labels = pandas.Series(["a", "b", "a", "c"])
            y = labels.map({"a": 1, "b": 2})
            """
        )
        assert self.fit_property("y", "shape") == (4,)

    def test_constructor_shape(self) -> None:
        self._walk(
            """
            X = data[["x1"]]
            y = pandas.Series([1, 2, 3])
            """
        )
        assert self.fit_property("y", "shape") == (3,)


class TestReindexGuarantees(_PandasTestCase):
    def test_conforms_to_the_given_columns(self) -> None:
        self._walk_method('reindex(columns=["x2", "new", "x1"])', columns=["x1", "x2", "x3"])
        expected = load(_NUMERIC)[["x1", "x2", "x3"]].reindex(columns=["x2", "new", "x1"])
        assert self.fit_property("X", "columns") == ["x2", "new", "x1"]
        assert self.fit_property("X", "shape") == expected.shape
        assert self.fit_property("X", "nunique", "new") == 0
        assert self.fit_property("X", "hasna", "new") is True
        assert self.fit_property("X", "nunique", "x2") == expected["x2"].nunique()
        assert_correlations_equal(self.fit_property("X", "spearman", "x1"), spearman_dict(expected, "x1"))
        assert_correlations_equal(self.fit_property("X", "spearman", "new"), spearman_dict(expected, "new"))

    def test_fills_new_columns(self) -> None:
        self._walk_method('reindex(["x1", "new"], axis=1, fill_value=0)', columns=["x1"])
        assert self.fit_property("X", "value_counts", "new") == {0: 10000}
        assert self.fit_property("X", "hasna", "new") is False

    def test_reindexing_rows_needs_the_index_lineage(self) -> None:
        self._walk_method("reindex([1, 2, 3])", columns=["x1"])
        assert_caused_by(lambda: self.fit_property("X", "columns"), GuaranteeNotImplementedError)


class TestSelectDtypesGuarantees(_PandasTestCase):
    @pytest.mark.parametrize(
        ("call", "keywords"),
        [
            ('select_dtypes(include="number")', dict(include="number")),
            ("select_dtypes(include=[numpy.number])", dict(include=[numpy.number])),
            ('select_dtypes(exclude=["object"])', dict(exclude=["object"])),
            ("select_dtypes(include=object)", dict(include=object)),
        ],
    )
    def test_selects_columns_by_dtype(self, call: str, keywords: dict) -> None:
        self._walk_method(call, columns=["x1", "color", "x2", "size"], data=_MIXED)
        expected = load(_MIXED)[["x1", "color", "x2", "size"]].select_dtypes(**keywords)
        assert self.fit_property("X", "columns") == list(expected.columns), call
        assert self.fit_property("X", "shape") == expected.shape, call
        first = expected.columns[0]
        assert self.fit_property("X", "value_counts", first) == expected[first].value_counts().to_dict(), call
        assert set(self.fit_property("X", "spearman", first)) == set(expected.columns), call


class TestOtherDataFrameGuarantees(_PandasTestCase):
    def test_where_keeps_the_structure(self) -> None:
        self._walk_method("where(X > 0)", columns=["x1", "x2"])
        assert self.fit_property("X", "columns") == ["x1", "x2"]
        for property_name in ["nunique", "hasna", "spearman"]:
            assert_not_derivable(lambda: self.fit_property("X", property_name, "x1"), guarantee_prefix="DF-0053")

    def test_dropna_keeps_the_dtype(self) -> None:
        self._walk_method("dropna()", columns=["x1", "x2"], data=_MISSING)
        assert self.fit_property("X", "dtype", "x1") == load(_MISSING)["x1"].dropna().dtype.name

    def test_fillna_combines_dtypes(self) -> None:
        self._walk_method('fillna("unknown")', columns=["x1", "x2"], data=_MISSING)
        expected = load(_MISSING)[["x1", "x2"]].fillna("unknown")
        assert self.fit_property("X", "dtype", "x1") == expected["x1"].dtype.name == "object"
        assert self.fit_property("X", "dtype", "x2") == expected["x2"].dtype.name == "float64"

    def test_rename_axis_keeps_the_shape(self) -> None:
        self._walk_method('rename_axis("rows")', columns=["x1", "x2"])
        assert self.fit_property("X", "shape") == (10000, 2)

    def test_drop_duplicates_counts_are_not_derivable(self) -> None:
        self._walk_method("drop_duplicates()", columns=["x1", "x2"])
        for property_name in ["value_counts", "spearman"]:
            assert_not_derivable(lambda: self.fit_property("X", property_name, "x1"), guarantee_prefix="DF-0060")

    def test_query_on_other_columns_is_not_derivable(self) -> None:
        self._walk_method('query("x2 > 3")', columns=["x1", "x2"])
        assert self.fit_property("X", "columns") == ["x1", "x2"]
        for property_name in ["nunique", "value_counts"]:
            assert_not_derivable(lambda: self.fit_property("X", property_name, "x1"), guarantee_prefix="DF-0066")

    def test_query_on_the_target_column_filters_its_counts(self) -> None:
        self._walk_method('query("x1 > 3 and x1 != 7")', columns=["x1", "x2"])
        expected = load(_NUMERIC)[["x1", "x2"]].query("x1 > 3 and x1 != 7")
        assert self.fit_property("X", "value_counts", "x1") == expected["x1"].value_counts().to_dict()
        assert self.fit_property("X", "nunique", "x1") == expected["x1"].nunique()

    def test_bfill_counts_of_columns_with_missing_values_are_not_derivable(self) -> None:
        self._walk_method("bfill()", columns=["x1", "x2"], data=_MISSING)
        assert self.fit_property("X", "value_counts", "x2") == load(_MISSING)["x2"].value_counts().to_dict()
        assert_not_derivable(lambda: self.fit_property("X", "value_counts", "x1"), guarantee_prefix="DF-0065")


class TestMeltGuarantees(_PandasTestCase):
    def test_unpivots_value_columns(self) -> None:
        self._walk(
            """
            frame = data[["x1", "x2", "x3"]]
            X = pandas.melt(frame, id_vars=["x1"], value_vars=["x2", "x3"], var_name="feature")
            y = labels["y"]
            """,
            data=_MISSING,
        )
        data = load(_MISSING)[["x1", "x2", "x3"]]
        expected = pandas.melt(data, id_vars=["x1"], value_vars=["x2", "x3"], var_name="feature")
        assert self.fit_property("X", "columns") == list(expected.columns)
        assert self.fit_property("X", "shape") == expected.shape
        for column in expected.columns:
            assert self.fit_property("X", "nunique", column) == expected[column].nunique(), column
            assert self.fit_property("X", "hasna", column) == expected[column].hasnans, column
            assert self.fit_property("X", "value_counts", column) == expected[column].value_counts().to_dict(), column
        assert_not_derivable(lambda: self.fit_property("X", "spearman", "value"), guarantee_prefix="PD-0025")


def test_nan_is_missing() -> None:
    # Guards the module's assumption that `math.nan` marks a missing value, as `hasna` does.
    assert pandas.isna(math.nan)
