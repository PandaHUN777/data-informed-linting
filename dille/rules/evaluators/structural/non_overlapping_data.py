import itertools
import logging
from typing import List, Mapping

from astroid import nodes

from dille.astroid_tools.kwargs.enriched_kwargs import EnrichedKwargs, build_enriched_kwargs_from_call
from dille.astroid_tools.types import AstroidName
from dille.exceptions.dille_exception import DilleException
from dille.extract_pipeline.pipeline_extracter import PipelineCallNode, PipelineExtracter, PipelineNode
from dille.rules.evaluator import RuleEvaluationContext

logger = logging.getLogger(__name__)


def use_random_train_and_test_data(
    context: RuleEvaluationContext, *, test_data_parameter: str, train_data_parameter: str
) -> bool:
    train_test_split_name = "train_test_split"
    random_state_parameter = "random_state"
    data_parameter = "arrays"

    xtest: AstroidName = context.kwargs.get(test_data_parameter)
    last_fit = context.state.call_tracer.get_last_call_of_type(context.call_node, "sklearn.ensemble.RandomForestClassifier.fit")
    if last_fit is None:
        raise DilleException("Could not find a last fit call.")
    if not isinstance(last_fit, nodes.Call):
        raise DilleException("Last fit was not a Call object.")
    fit_kwargs: EnrichedKwargs = build_enriched_kwargs_from_call(last_fit, context.state, set_defaults=False)
    xtrain: AstroidName = fit_kwargs.get(train_data_parameter)
    pe = PipelineExtracter(context.state)
    # We extract the train and test pipelines pipelines.
    # Note that this pipeline does not include the random forest model and the fit call.
    # We're querying its input data; i.e., up until and including the penultimate step.
    train_pipeline = pe.extract_for(xtrain)
    test_pipeline = pe.extract_for(xtest)
    if train_pipeline is None or test_pipeline is None:
        raise DilleException("Train and test pipelines cannot be None")
    pe.set_children()
    train_pipeline = train_pipeline.as_mapping()
    test_pipeline = test_pipeline.as_mapping()

    if len(train_pipeline) == 0 or len(test_pipeline) == 0:
        raise DilleException("There is no pipeline.")

    train_split = _get_function_with_name(train_pipeline, func_name=train_test_split_name)
    test_split = _get_function_with_name(test_pipeline, func_name=train_test_split_name)
    has_no_train_test_split = len(train_split) == 0 or len(test_split) == 0

    different_files = False
    if has_no_train_test_split:
        has_same_csv_path = _has_same_csv_path(context, train_pipeline, test_pipeline)
        different_files = not has_same_csv_path

    if has_no_train_test_split and not different_files:
        return False

    # What does it mean when they have multiple splits in a single pipeline? Does this happen.
    if len(train_split) > 1 or len(test_split) > 1:
        logger.info("Found an instance with multiple train_test splits in the pipeline.")

    shared_train_test_split = [(trs, tes) for trs, tes in itertools.product(train_split, test_split) if _is_same_node(trs, tes)]

    # If they have different splits, they could still yield the
    # same results if their seeds are the same.
    if len(shared_train_test_split) == 0 and not has_no_train_test_split:
        train_call = train_split[0].ast_node
        test_call = test_split[0].ast_node
        if not isinstance(train_call, nodes.Call) or not isinstance(test_call, nodes.Call):
            raise RuntimeError("Train or test node was not a nodes.Call object.")
        train_kwargs = build_enriched_kwargs_from_call(train_call, context.state)
        test_kwargs = build_enriched_kwargs_from_call(test_call, context.state)
        train_seed = train_kwargs.get_const(random_state_parameter)
        test_seed = test_kwargs.get_const(random_state_parameter)
        if train_seed != test_seed:
            return False
        # When the seeds are te same, the input pipeline pairs need to be equivalent.
        # TODO: It would be the preferred way to use `get_parent_from_keyword`; however,
        # it currently doesn't return an array of elements properly
        train_pipelines = train_kwargs.get(data_parameter)
        test_pipelines = test_kwargs.get(data_parameter)
        train_pipeline = next(ele for ele in train_split[0].parents if _is_same_node(ele, train_pipeline))
        test_pipeline = next(ele for ele in test_split[0].parents if _is_same_node(ele, test_pipeline))
        weakly_equivalent = _are_weakly_equivalent_pipelines(train_pipelines, test_pipelines)
        if not weakly_equivalent:
            return False

    if len(shared_train_test_split) > 1:
        raise NotImplementedError("No support for multiple train test split calls.")

    return True


def _get_function_with_name(train_pipeline: Mapping, func_name: str) -> List[PipelineCallNode]:
    func_with_name = [
        node
        for node in train_pipeline.values()
        # type: ignore
        if isinstance(node.ast_node, nodes.Call) and node.ast_node.func.attrname == func_name
    ]
    return func_with_name


def _are_weakly_equivalent_pipelines(train_pipelines, test_pipelines) -> bool:
    are_equivalent = all(
        _is_weakly_equivalent_pipeline(train_pipeline, test_pipeline)
        for train_pipeline, test_pipeline in zip(train_pipelines, test_pipelines)
    )
    return are_equivalent


def _is_weakly_equivalent_pipeline(train_pipeline, test_pipeline) -> bool:
    is_equivalent = all(
        _is_same_node(train_parent, test_parent)
        for train_parent, test_parent in zip(train_pipeline.parents, test_pipeline.parents)
    )
    return is_equivalent


def _is_same_node(node_a: PipelineNode | nodes.NodeNG, node_b: PipelineNode | nodes.NodeNG) -> bool:
    """Weak comparison of being the same node based on the location the node represents."""
    if isinstance(node_a, PipelineNode):
        node_a = node_a.ast_node
    if isinstance(node_b, PipelineNode):
        node_b = node_b.ast_node
    is_same = (
        node_a.lineno == node_b.lineno
        and node_a.end_lineno == node_b.end_lineno
        and node_a.col_offset == node_b.col_offset
        and node_a.end_col_offset == node_b.end_col_offset
    )
    return is_same


def _has_same_csv_path(context: RuleEvaluationContext, train_pipeline, test_pipeline) -> bool:
    # We compare file paths, assuming that loading different
    # files is equivalent to separate, randomf splits.
    train_file = _get_function_with_name(train_pipeline, func_name="read_csv")
    test_file = _get_function_with_name(test_pipeline, func_name="read_csv")
    if len(train_file) > 1 or len(test_file) > 1:
        raise NotImplementedError("No support for multiple read_csv calls")
    if len(train_file) == 0 or len(test_file) == 0:
        return False
    train_file_kwargs = build_enriched_kwargs_from_call(train_file[0].ast_node, context.state)
    test_file_kwargs = build_enriched_kwargs_from_call(test_file[0].ast_node, context.state)
    test_file_path = train_file_kwargs.get_const("filepath_or_buffer")
    train_file_path = test_file_kwargs.get_const("filepath_or_buffer")
    are_same = test_file_path == train_file_path
    return are_same
