import logging

import astroid.nodes as nodes
from pylint.checkers import BaseChecker

from dille.ast_transformation.node_identity import get_identity, has_identity
from dille.astroid_tools.call_name_resolver import CallNameResolver
from dille.astroid_tools.kwargs.node_kwarg_resolver import NodeKwargResolver
from dille.base.checker_state import CheckerState

# from dille.ast_transformation.old.transform import MLCodeTransformer
from dille.base.dataset_api_conflict_checker_config import DatasetApiConflictCheckerConfig
from dille.data_loading.precomputed.writer import PrecomputeWriter
from dille.exceptions.safe import safe
from dille.guarantees.calculator import GuaranteeCalculator
from dille.guarantees.calculators.shadow import reset_property_calculator
from dille.guarantees.guarantee_registry import GuaranteeRegistry
from dille.rules.evaluator import RuleEvaluator
from dille.rules.rule import Rule
from dille.rules.rule_registry import RuleRegistry
from dille.tracing.call_tracer import CallTracer
from dille.tracing.data_tracer import DataTracer
from dille.tracing.property_resolver import PropertyResolver
from dille.util.pylint_id_counter import PylintIDCounter

# TODO: We could actively consider sklearn's pipelines somehow:
# https://scikit-learn.org/1.5/modules/generated/sklearn.pipeline.Pipeline.html#pipeline
# it does not seem to be very actively used, however.

logger = logging.getLogger(__name__)

RULE_ID_FORMAT = "dille-{id}-{name}"


class DatasetApiConflictChecker(BaseChecker):
    """
    General checker interface that is responsible for propagating checker interface methods
    (i.e., visiting a specific AST node) to control logic. This includes tracing method
    calls, dataset properties, evaluating rules, and evaluating API guarantees.
    """

    # TODO: We probably want to separate BaseChecker interface methods and control logic into different classes (MVC-like).
    # Preferably, this should ONLY be a checker; currently, it also does node transformation, and persistent state management

    name = "data-api-conflict"
    priority = -1
    msgs = dict()
    options = tuple()

    def __init__(self, linter, config: DatasetApiConflictCheckerConfig | None = None):
        # TODO: The analysis state (data tracer, call tracer, the imports cached by `CallNameResolver`,
        # the kwargs cached by `NodeKwargResolver`, and the `functools.cache`d methods in the tracing code)
        # is created once per checker and never reset between modules. When multiple files are analyzed in
        # one run, traces of earlier files leak into later ones; e.g., `DataTrace._get_properties_at` assumes
        # timestamps (line numbers) are inserted in ascending order, which no longer holds across files, so
        # names can resolve to another file's assignments or fail to resolve at all. We currently assume the
        # tool is completely restarted for each analyzed file. Fixing this requires resetting (or scoping by
        # module) all of this state, e.g., in `visit_module`, which is not a trivial change.
        self._state = CheckerState()
        state = self._state

        state.config = config if config else DatasetApiConflictCheckerConfig()

        state.data_tracer = DataTracer()
        state.call_tracer = CallTracer(state)

        # TODO: Add something like this back when the Code Transformer is fixed.
        # self._tree_transformer = MLCodeTransformer()

        state.call_name_resolver = CallNameResolver(state)
        state.node_kwarg_resolver = NodeKwargResolver(state)

        state.guarantee_registry = GuaranteeRegistry()
        state.guarantee_registry.discover_many_packages(state.config.guarantee_definition_packages)
        state.guarantee_calculator = GuaranteeCalculator(state)

        state.property_resolver = PropertyResolver(state)

        state.rule_registry = RuleRegistry()
        state.rule_registry.discover_many_packages(state.config.rule_definition_packages)
        self._rule_evaluator = RuleEvaluator(state)
        self.refresh_registries()

        # # NOTE: `super` MUST be called after our initialization as it caches `msgs` etc.
        # # This means we have to set those properly upfront and cannot update them afterwards.
        super().__init__(linter)

    @property
    def state(self) -> CheckerState:
        return self._state

    def refresh_registries(self) -> None:
        """Apply configured filters and rebuild checker metadata after injection."""
        self._state.guarantee_registry.prune(
            include_prefixes=self._state.config.guarantee_include_prefixes,
            include_tags=self._state.config.guarantee_include_tags,
            exclude_tags=self._state.config.guarantee_exclude_tags,
        )
        self._state.rule_registry.prune(
            include_prefixes=self._state.config.rule_include_prefixes,
            include_tags=self._state.config.rule_include_tags,
            exclude_tags=self._state.config.rule_exclude_tags,
        )
        self._register_rules()
        alias_endpoint_sources = [
            entry.api_endpoint for entry in (*self._state.rule_registry.all(), *self._state.guarantee_registry.all())
        ]
        self._state.call_name_resolver.set_aliases(alias_endpoint_sources)

    def check_consistency(self) -> None:
        """
        We overwrite this method from the BaseChecker because the base implementation
        assumes the prefix of the message ID is the same; i.e., if we use W52xx, then
        all rules must start with W52, meaning we can have at most 100 rules. We have
        400+ rules, so it's impossible to meet this assumption. Hence why we disabled
        check_consistency.
        """
        # TODO: A lot of rules are semantically very similar; we should probably
        # group their error codes somehow for clarity.
        pass

    def _register_rules(self):
        counter = PylintIDCounter(id_type="W", id_number=5200)
        msgs = dict()
        # Adds a stub rule, allowing you to run the checker without
        # actually enforcing anything; it's the first one, making its
        # ID deterministic.
        msgs[counter.get_next()] = ("Dille stub", "dille-stub", "Dille stub: ...")
        rules = self._state.rule_registry.all()
        for rule in rules:
            key = counter.get_next()
            rule_name = rule.name.replace("_", " ").title()
            msgs[key] = (
                # Entry name
                rule_name,
                # Entry ID (we use this to reference the entry)
                rule.id,
                # Entry message
                f"{rule.api_endpoint}: {rule.description if rule.description else rule_name}",
            )
        self.msgs = msgs
        self._rule_id_to_msgs_id_mapping = {rule[1]: msg_id for msg_id, rule in msgs.items()}

    @safe
    def close(self):
        super().close()
        if self._state.config.create_precomputed_files_on_close:
            logger.info("Writing precomputed properties to file(s)")
            writer = PrecomputeWriter(
                self._state.config.precompute_writer_type,
                self._state.config.global_precomputed_output_file_path,
                self._state.config.local_precomputed_properties_file_name_format,
            )
            writer.write()
        reset_property_calculator()

    def visit_assign(self, node: nodes.Assign) -> None:
        for target in node.targets:
            self._add_data_trace(target)

    def visit_annassign(self, node: nodes.AnnAssign) -> None:
        self._add_data_trace(node.target)

    def visit_call(self, node: nodes.Call) -> None:
        self._evaluate_rules(node)
        self._add_call_trace(node)

    @safe
    def _add_data_trace(self, node: nodes.NodeNG):
        self._state.data_tracer.add_trace(node)

    @safe
    def _add_call_trace(self, node: nodes.Call | nodes.AnnAssign | nodes.Assign):
        self._state.call_tracer.add_trace(node)

    @safe
    def _evaluate_rules(self, node: nodes.Call):
        failed_rules = self._rule_evaluator.evaluate_rules_for_call(node)
        for rule in failed_rules:
            self._report_failed_rule(node, rule)

    def _report_failed_rule(self, node: nodes.Call, failed_rule: Rule) -> None:
        # TODO: Reported locations refer to the transformed source, not the user's original source.
        # `has_identity` is always False in the live pipeline: identities are only set by the unused
        # astroid transformers in `dille.ast_transformation.transformers`, whereas the live (old) pipeline
        # in `dille.ast_transformation.old` runs with `get_trace=False` (see `dille.api._do_analysis`), so
        # its trace is discarded. As a result, every message falls through to the `else` branch and is
        # reported at the transformed node's line/column. Note that `node_identity` also keys identities
        # by `id(node)` in a global dict, which leaks memory and can return stale identities after ids are reused.
        if has_identity(node):
            # Grabs the pre-AST-transformed node details.
            origin = get_identity(node)
            self.add_message(
                failed_rule.id,
                line=origin.lineno,
                end_lineno=origin.end_lineno,
                col_offset=origin.col_offset,
                end_col_offset=origin.end_col_offset,
            )
        else:
            logger.warning("Reporting failed contract without traced identity")
            self.add_message(failed_rule.id, node=node)
