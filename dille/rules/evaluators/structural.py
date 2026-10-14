import itertools
import logging
from collections.abc import Sequence
from typing import List, Mapping, Tuple

from astroid import nodes

from dille.rules.evaluator import RuleEvaluationContext
from dille.astroid_tools.kwargs.enriched_kwargs import EnrichedKwargs, build_enriched_kwargs_from_call
from dille.astroid_tools.node_timestamp import get_timestamp_from
from dille.astroid_tools.node_to_string import node_to_string
from dille.astroid_tools.types import AstroidName
from dille.exceptions.dille_exception import DilleException
from dille.extract_pipeline.pipeline_extracter import PipelineCallNode, PipelineExtracter, PipelineNode
from dille.util.command_helper import CommandHelper

logger = logging.getLogger(__name__)


class PipelineConsistencyEvaluator(CommandHelper[PipelineNode, bool]):
    # NOTE: Please, in this class, keep everything in the order: train, test. Otherwise, it'll get confusing.

    _TRAIN_TRANSFORMATIONS = {"fit_transform", "transform"}
    _TEST_TRANSFORMATIONS = {"transform"}

    def __init__(self, context: RuleEvaluationContext) -> None:
        super().__init__(command_prefix="_evaluate_pipeline_", command_suffix_resolver=self._pipeline_node_to_suffix)

        self._context = context

        self._train_pipeline: Mapping[str, PipelineNode]
        self._test_pipeline: Mapping[str, PipelineNode]

        # Initial population; tuple = (train_node, test_node)
        self._work_queue: List[Tuple[PipelineNode, PipelineNode]] = list()

    def _pipeline_node_to_suffix(self, node: PipelineNode) -> str:
        clz = node.ast_node.__class__.__name__.lower()
        return clz

    def evaluate(self):
        """
        Evaluates the structural consistency of the code's pipeline.
        """

        train_leaf, test_leaf = self._build_pipelines()
        self._update_work_queue(train_leaf, test_leaf)

        while len(self._work_queue) > 0:
            is_correct = self._evaluate_pipeline_step()
            if not is_correct:
                return False

        return True

    def _build_pipelines(self):

        def __get_pipeline_leaf(node: AstroidName):
            """Helper method to standardize extraction for train/test pipelines."""
            try:
                pipeline = pe.extract_for(node)
            except Exception as ex:
                raise DilleException(f"Failed constructing pipeline {node_to_string(node)}") from ex
            pipeline = pipeline.as_mapping()
            canonical_name = self._context.state.data_tracer.resolve_to_canonical_name_node(node)
            canonical_name = node_to_string(canonical_name)
            leaf = pipeline[canonical_name]
            return pipeline, leaf

        # Extracts the predict/fit calls.
        xtest: AstroidName = self._context.kwargs.get("X")
        last_fit = self._context.state.call_tracer.get_last_call_of_type(
            self._context.call_node, "sklearn.ensemble.RandomForestClassifier.fit"
        )
        if last_fit is None:
            raise TypeError("last_fit cannot be None.")
        fit_kwargs: EnrichedKwargs = build_enriched_kwargs_from_call(last_fit, self._context.state, set_defaults=False)
        xtrain: AstroidName = fit_kwargs.get("X")
        pe = PipelineExtracter(self._context.state)

        # We extract the train and test pipelines pipelines.
        # Note that this pipeline does not include the random forest model and the fit call.
        # We're querying its input data; i.e., up until and including the penultimate step.
        train_pipeline, train_leaf = __get_pipeline_leaf(xtrain)
        test_pipeline, test_leaf = __get_pipeline_leaf(xtest)

        # We remove their intersect, as that's identical by definition.
        shared_pipeline = {key for key in test_pipeline.keys() if key in train_pipeline}
        self._train_pipeline = {key: value for key, value in train_pipeline.items() if key not in shared_pipeline}
        self._test_pipeline = {key: value for key, value in test_pipeline.items() if key not in shared_pipeline}

        return train_leaf, test_leaf

    def _update_work_queue(self, train_node: PipelineNode, test_node: PipelineNode):
        """Adds entries to the work queue based on the type of AST node that is address."""
        # We skip names because the pipeline represents both the data and control flow, where
        # names are data flow elements, which we do not care about in this context, as
        if isinstance(train_node.ast_node, AstroidName):
            # and isinstance(test_leaf.node, AstroidName) # redundant check as we know they're the same type.
            # parents are always the same length, as we tested that before.
            for train_parent, test_parent in zip(train_node.parents, test_node.parents):
                self._add_to_work_queue(train_parent, test_parent)
        else:
            self._add_to_work_queue(train_node, test_node)

    def _add_to_work_queue(self, train_node: PipelineNode, test_node: PipelineNode):
        """
        Adds the specified nodes to the work queue, if they are not identical.
        Typically, this is exclusvely used by `_update_work_queue`.
        """
        train_id = node_to_string(train_node.ast_node)
        test_id = node_to_string(test_node.ast_node)
        if train_id == test_id:
            # We skip these, as they are identical by definition.
            # We do this using semantic IDs, as these are unique enough
            # and faster than field-by-field comparison,
            # while literal memory comparison is impossible as they're copied
            # objects.
            return
        pair = (train_node, test_node)
        self._work_queue.append(pair)

    def _evaluate_pipeline_step(self) -> bool:
        train_step, test_step = self._work_queue.pop()

        # We are looking at isomorphisms in terms of transformations.
        # NOTE: Requiring an isomorphic relation might be too strict.
        if not self._have_identical_internal_structure(train_step, test_step):
            return False

        # We resolve the command with the train step as its type is identical to the test step.
        result = self.invoke_command(command=train_step, train_step=train_step, test_step=test_step)
        return result

    def _evaluate_pipeline_assignname(self, train_step: PipelineNode, test_step: PipelineNode) -> bool:
        # There's nothing to evaluate for names, so we're just passing through.
        for train_parent, test_parent in zip(train_step.parents, test_step.parents):
            self._update_work_queue(train_parent, test_parent)
        return True

    def _evaluate_pipeline_call(self, train_step: PipelineCallNode, test_step: PipelineCallNode) -> bool:
        if not isinstance(train_step.ast_node, nodes.Call) or not isinstance(train_step.ast_node.func, nodes.Attribute):
            raise TypeError(
                "Expected train_step.ast_node to be a Call with an Attribute func, "
                f"received {type(train_step.ast_node)} and {type(train_step.ast_node.func)}."
            )
        if not isinstance(test_step.ast_node, nodes.Call) or not isinstance(test_step.ast_node.func, nodes.Attribute):
            raise TypeError(
                "Expected test_step.ast_node to be a Call with an Attribute func, "
                f"received {type(test_step.ast_node)} and {type(test_step.ast_node.func)}."
            )
        train_name = train_step.ast_node.func.attrname  # type: ignore
        test_name = test_step.ast_node.func.attrname  # type: ignore
        if (train_name in self._TRAIN_TRANSFORMATIONS) ^ (test_name in self._TEST_TRANSFORMATIONS):
            # We don't know one of them, but we know the other, so they're certainly not consistent.
            return False
        if not (train_name in self._TRAIN_TRANSFORMATIONS and test_name in self._TEST_TRANSFORMATIONS):
            raise NotImplementedError(f"Unsupported transformation {train_name}, {test_name}")
        # This is currently restricted to sklearn-like transformations, which all specify `self`.
        train_model_name = train_step.get_parent_from_keyword("self")
        test_model_name = test_step.get_parent_from_keyword("self")

        if train_model_name is None or test_model_name is None:
            raise RuntimeError("Could not find train and test data")

        if not self._have_identical_internal_structure(train_model_name, test_model_name):
            return False

        if not isinstance(train_model_name.ast_node, AstroidName) or not isinstance(test_model_name.ast_node, AstroidName):
            raise RuntimeError('Train and test model names were not AstroidName objects.')

        if train_model_name.ast_node.name != test_model_name.ast_node.name:
            logger.info("Train and test data are not transformed using the same model.")
            return False

        # Verifies if the test data was transformed using the training data.
        fit_call = self._context.state.call_tracer.get_last_call_of_type(test_step.ast_node, ["*.fit", "*.fit_transform"])
        if fit_call is None:
            raise TypeError("fit_call cannot be None.")
        fit_kwargs: EnrichedKwargs = build_enriched_kwargs_from_call(fit_call, self._context.state, set_defaults=False)
        if not fit_kwargs.has("X"):
            raise NotImplementedError("No support for transforms with data argument names other than 'X'")
        # TODO: It's not the standard that this argument is called `X`. Some libraries use another
        # argument name; e.g., `TfidfVectorizer.fit`
        fit_dataset: AstroidName = fit_kwargs.get("X")
        train_dataset: AstroidName = train_step.kwargs.get("X")
        if train_dataset is None:
            raise TypeError("train_dataset cannot be None.")
        if not isinstance(train_dataset, AstroidName):
            raise TypeError(f"Expected AstroidName for train_dataset, received {type(train_dataset)}")
        if fit_dataset.name != train_dataset.name:
            # It should be trained on the train dataset.
            return False

        # The fit step must have happened before (or at [`fit_transform`]) the transformation step.
        fit_timestamp = get_timestamp_from(fit_call)
        transform_timestamp = get_timestamp_from(train_step.ast_node)
        if transform_timestamp < fit_timestamp:
            return False

        # The fit step cannot have happened before the previous transformation,
        # as that would mean its fitted on different data.
        prev_data = train_step.get_parent_from_keyword("X")
        if prev_data is None:
            raise RuntimeError('Could not find previous data.')
        if len(prev_data.parents) > 1:
            raise NotImplementedError("The queried data was assigned a tuple value.")
        prev_train_transform = prev_data.parents[0]
        prev_train_transform_timestamp = get_timestamp_from(prev_train_transform.ast_node)
        if fit_timestamp <= prev_train_transform_timestamp:
            return False

        for train_parent, test_parent in zip(train_step.parents, test_step.parents):
            self._update_work_queue(train_parent, test_parent)

        return True

    @staticmethod
    def _have_identical_internal_structure(node_a: PipelineNode, node_b: PipelineNode) -> bool:
        """
        Checks if the internal structure of a node is equal to another in terms
        of AST types and the number of parents.
        """
        if type(node_a.ast_node) is not type(node_b.ast_node):
            logger.info(
                "Structural test failed: train and test leaves do not have" f"same type {node_a.ast_node=}, {node_b.ast_node}"
            )
            return False
        if len(node_a.parents) != len(node_b.parents):
            logger.info(
                "Structural test failed: Train and test leaves do not have"
                f"the same number of parents {len(node_a.parents)=}, {len(node_b.parents)=}."
            )
            return False
        return True


def no_unequal_data_preprocessing_between_pipelines(context: RuleEvaluationContext) -> bool:
    evaluator = PipelineConsistencyEvaluator(context)
    result = evaluator.evaluate()
    return result


def use_random_train_and_test_data(context: RuleEvaluationContext, *, test_data_parameter: str, train_data_parameter: str) -> bool:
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


def preserve_column_order(
    context: RuleEvaluationContext, target: str, other_methods: str | Sequence[str], other_target: str
) -> bool:
    current = context.kwargs.get(target)
    if not isinstance(current, nodes.NodeNG):
        raise TypeError(f"{target} must be an astroid node")
    current_columns = context.state.property_resolver.get_properties(node=current, properties="columns")

    fit_call = context.state.call_tracer.get_last_call_of_type(context.call_node, other_methods)
    if fit_call is None:
        raise DilleException(f"Could not find any previous call matching {other_methods}")
    fit_kwargs = build_enriched_kwargs_from_call(fit_call, context.state)
    fitted_data = fit_kwargs.get(other_target)
    if not isinstance(fitted_data, nodes.NodeNG):
        raise TypeError(f"{other_target} in the fitted call must be an astroid node")
    fitted_columns = context.state.property_resolver.get_properties(node=fitted_data, properties="columns")
    return list(current_columns) == list(fitted_columns)
