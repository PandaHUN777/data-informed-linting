import logging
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
