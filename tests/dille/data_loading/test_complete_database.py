"""Class which test ChainIndexingPandasChecker."""

from pathlib import Path
from unittest.mock import Mock

import pandas as pd
import pytest
from astroid import nodes

from dille.astroid_tools.kwargs.function_interface import get_function_interface
from dille.astroid_tools.kwargs.kwargs import Kwarg, Kwargs, build_kwargs_from_call
from dille.base.checker_state import CheckerState
from dille.base.dataset_api_conflict_checker_config import DatasetApiConflictCheckerConfig
from dille.data_loading.csv_loaders.complete_dataset import DATASET_ACCESS_INVOCATION, CompleteDatasetCalculator
from dille.guarantees.calculator import GuaranteeCalculationContext
from dille.util.importing.dynamic_imports import import_method
from dille.util.invocation_counter import InvocationCounter
from tests.resources.resource_management import load_data_based_script_as_ast
from tests.util.ast_node_finder import find_node, string_match


class TestCompleteDatabaseLoader:
    """Class which test hainIndexingPandasChecker."""

    def test_pandas_read_csv_returned_shape(self):
        tree = load_data_based_script_as_ast("pd_load_data", ["numeric_uniform_dataset"])
        function_id = "pandas.read_csv"
        read_csv_call_expr = find_node(tree.body, is_included_filter=string_match(function_id))
        func = import_method(function_id)
        func_interface = get_function_interface(func)
        kwargs = build_kwargs_from_call(read_csv_call_expr.value, func_interface, True)
        config = DatasetApiConflictCheckerConfig()
        csv_loader = CompleteDatasetCalculator(config)
        context = _guarantee_factory(config, read_csv_call_expr.value, kwargs)
        df = csv_loader.load_dataframe(context=context)
        all_data_is_numeric = all(pd.api.types.is_numeric_dtype(t) for t in df.dtypes)
        assert all_data_is_numeric
        assert df.shape[0] == 10000
        assert df.shape[1] == 100

    def test_counts_successful_dataset_access_per_file(self, tmp_path: Path):
        csv_path = tmp_path.joinpath("data.csv")
        csv_path.write_text("a,b\n1,2\n", encoding="utf-8")
        context = _file_access_context(csv_path)

        CompleteDatasetCalculator(context.state.config).load_dataframe(context=context)

        counts = context.state.invocation_counter.to_dict()
        assert counts == {DATASET_ACCESS_INVOCATION: {str(csv_path): dict(failed_with_error=0, no_error=1)}}

    def test_counts_failed_dataset_access_per_file(self, tmp_path: Path):
        csv_path = tmp_path.joinpath("missing.csv")
        context = _file_access_context(csv_path)

        for _ in range(2):
            with pytest.raises(FileNotFoundError):
                CompleteDatasetCalculator(context.state.config).load_dataframe(context=context)

        counts = context.state.invocation_counter.to_dict()
        assert counts == {DATASET_ACCESS_INVOCATION: {str(csv_path): dict(failed_with_error=2, no_error=0)}}


def _file_access_context(csv_path: Path) -> GuaranteeCalculationContext:
    kwargs = Kwargs(dict(filepath_or_buffer=Kwarg(nodes.Const(str(csv_path)))))
    context = _guarantee_factory(DatasetApiConflictCheckerConfig(), Mock(), kwargs)
    return context


def _guarantee_factory(
    config: DatasetApiConflictCheckerConfig, node: nodes.Call, kwargs: Kwargs
) -> GuaranteeCalculationContext:
    state = CheckerState()
    state.config = config
    state.invocation_counter = InvocationCounter()
    state.node_kwarg_resolver = Mock(get=Mock(return_value=kwargs))
    guar = GuaranteeCalculationContext(
        state=state,
        node=node,
        property_name=None,  # type: ignore
        output_idx=None,
        target_column=None,
        guarantee=None,  # type: ignore
    )
    return guar
