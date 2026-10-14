import json
import logging
from typing import Any, Mapping, Optional, Sequence, Tuple

from astroid import nodes

from dille.astroid_tools.node_to_string import node_to_string
from dille.exceptions.dille_exception import DilleException
from dille.extract_pipeline.formatters.base_formatter import BaseFormatter
from dille.extract_pipeline.pipeline_extracter import BrokenPipelineNode, PipelineCallNode, PipelineNode
from dille.util.command_helper import CommandHelper
from dille.util.pylint_id_counter import PylintIDCounter

logger = logging.getLogger(__name__)

# Node id, as minted by `PylintIDCounter` (e.g. "C0001" / "E0001").
NodeId = str
JSONDict = dict[str, Any]

# Keys used in the exported JSON structure. Centralised here so the "shape"
# of an exported node is documented in one place and never hand-typed twice.
_ID_KEY = "id"
_TYPE_KEY = "type"
_SEMANTIC_NAME_KEY = "semantic_name"
_COL_OFFSET_KEY = "col_offset"
_END_COL_OFFSET_KEY = "end_col_offset"
_LINENO_KEY = "lineno"
_END_LINENO_KEY = "end_lineno"
_IS_ROOT_NODE_KEY = "is_root_node"
_REFERENCES_KEY = "references"
_PARAMETERS_KEY = "parameters"
_IMPORTED_NAME_KEY = "imported_name"
_VALUE_KEY = "value"
_ELEMENTS_KEY = "elements"
_IS_BROKEN_NODE_KEY = "is_broken_node"
_REASON_KEY = "reason"
_DELETE_MARKER_KEY = "__delete_node"


import json
from typing import Any

_MISSING = object()

class BestEffortEncoder(json.JSONEncoder):
    def encode(self, o: Any) -> str:
        sanitized_obj = self._sanitize_for_json(o)
        if sanitized_obj is _MISSING:
            sanitized_obj = None
        encoded_str = super().encode(sanitized_obj)
        return encoded_str

    
    def _sanitize_for_json(self, obj: Any) -> Any:
        if isinstance(obj, dict):
            cleaned_dict = dict()
            for k, v in obj.items():
                # JSON keys must be strings, ints, floats, bools, or None
                if not isinstance(k, (str, int, float, bool)) and k is not None:
                    continue
                
                cleaned_val = self._sanitize_for_json(v)
                if cleaned_val is not _MISSING:
                    cleaned_dict[k] = cleaned_val
            result = cleaned_dict
            return result

        elif isinstance(obj, (list, tuple, set)):
            cleaned_list = list()
            for item in obj:
                cleaned_item = self._sanitize_for_json(item)
                if cleaned_item is not _MISSING:
                    cleaned_list.append(cleaned_item)
            result = cleaned_list
            return result

        else:
            try:
                json.dumps(obj)
                result = obj
            except (TypeError, OverflowError):
                result = _MISSING
            return result



class JSONFormatter(CommandHelper[PipelineNode, dict], BaseFormatter):
    """Formats a pipeline (a mapping of semantic-key -> `PipelineNode`) into JSON.

    Each `PipelineNode` becomes one entry in a flat `id -> extract` dict; nodes
    reference each other by id via a `"references"` list, so the exported
    structure is a graph rather than a nested tree.
    """

    KEY = "json"

    def __init__(self, **json_kwargs) -> None:
        CommandHelper.__init__(
            self,
            invoker=self,
            command_prefix="_extract_from_",
            command_suffix_resolver=self._pipeline_node_to_suffix,
            pass_command_to_invoker=True,
        )
        self._counter = PylintIDCounter(id_type="C")
        self._counter_broken = PylintIDCounter(id_type="E")
        self._key_to_id_mapping: dict[str, NodeId] = dict()
        self._nodes: dict[NodeId, JSONDict] = dict()
        self._json_kwargs = json_kwargs
        if 'cls' not in json_kwargs:
            json_kwargs['cls'] = BestEffortEncoder
        _validate_json_kwargs(self._json_kwargs)

    # ------------------------------------------------------------------ #
    # Public API
    # ------------------------------------------------------------------ #

    def export(self, pipelines: Mapping[str, PipelineNode]) -> str:
        self.export_as_dict(pipelines)
        return json.dumps(self._nodes, **self._json_kwargs)

    def export_as_dict(self, pipelines: Mapping[str, PipelineNode]) -> dict:
        for key, pipeline_node in pipelines.items():
            extract = self._extract_from_pipeline_node(pipeline_node)
            node_id = extract[_ID_KEY]
            self._nodes[node_id] = extract
            self._key_to_id_mapping[key] = node_id

        # Broken nodes get duplicated (one copy per reference site) by
        # `_replace_broken_references`; the original shared entry is only
        # kept around long enough to be copied from, then dropped here.
        self._nodes = {
            node_id: extract
            for node_id, extract in self._nodes.items()
            if not (_DELETE_MARKER_KEY in extract and extract[_ID_KEY] == node_id)
        }
        return self._nodes

    # ------------------------------------------------------------------ #
    # CommandHelper wiring
    # ------------------------------------------------------------------ #

    def _pipeline_node_to_suffix(self, command: PipelineNode) -> str:
        """Helper method for the `CommandHelper` interface."""
        if isinstance(command, BrokenPipelineNode):
            return "broken_node"
        return command.ast_node.__class__.__name__.lower()

    # ------------------------------------------------------------------ #
    # Core extraction
    # ------------------------------------------------------------------ #

    def _extract_from_pipeline_node(self, node: PipelineNode) -> JSONDict:
        ast_node = node.ast_node
        extract: JSONDict = {
            _ID_KEY: self._counter.get_next(),
            _TYPE_KEY: str(type(ast_node).__qualname__),
            _SEMANTIC_NAME_KEY: str(node),
            _COL_OFFSET_KEY: ast_node.col_offset,
            _END_COL_OFFSET_KEY: ast_node.end_col_offset,
            _LINENO_KEY: ast_node.lineno,
            _END_LINENO_KEY: ast_node.end_lineno,
            _IS_ROOT_NODE_KEY: node.is_root_node,
        }

        is_success, enriched_extract = self.safe_invoke_command(node)
        if not is_success:
            return extract
        if enriched_extract is None:
            raise DilleException("`enriched_extract` is None. This should not happen.")

        # Ensures that any referenced broken nodes are stored as separate,
        # per-reference entries rather than being shared.
        if _REFERENCES_KEY in enriched_extract:
            enriched_extract[_REFERENCES_KEY] = self._replace_broken_references(enriched_extract[_REFERENCES_KEY])

        extract.update(enriched_extract)
        return extract

    def _replace_broken_references(self, references: list[NodeId]) -> list[NodeId]:
        """Gives every broken-node reference its own id, instead of sharing one.

        A broken node may be referenced from several places; if it stayed
        shared, editing/annotating one occurrence would affect all of them.
        Each reference site gets a fresh copy, and the original shared entry
        is flagged for removal by `export_as_dict`.
        """
        ids_to_drop: set[NodeId] = set()
        for idx, reference_id in enumerate(references):
            referenced = self._nodes[reference_id]
            if _IS_BROKEN_NODE_KEY not in referenced:
                continue
            ids_to_drop.add(reference_id)
            new_id = self._counter_broken.get_next()
            references[idx] = new_id
            self._nodes[new_id] = referenced

        for dropped_id in ids_to_drop:
            self._nodes[dropped_id][_DELETE_MARKER_KEY] = True

        return references

    # ------------------------------------------------------------------ #
    # Per-node-type extractors (dispatched to by `CommandHelper`)
    # ------------------------------------------------------------------ #

    def _extract_from_call(self, node: PipelineCallNode) -> JSONDict:
        parameters: JSONDict = {}
        all_references: list[Optional[NodeId]] = []

        for keyword in node.kwargs.keywords():
            parent = node.get_parent_from_keyword(keyword)
            if parent is not None:
                value, keyword_references = self._resolve_parent_keyword(parent)
            else:
                value, keyword_references = self._resolve_literal_keyword(node, keyword)
            parameters[keyword] = value
            all_references.extend(keyword_references)

        enriched: JSONDict = {_PARAMETERS_KEY: parameters}
        if len(all_references) > 0:
            enriched[_REFERENCES_KEY] = all_references
        enriched[_IMPORTED_NAME_KEY] = node.imported_name
        return enriched

    def _resolve_parent_keyword(
        self, parent: PipelineNode | list[PipelineNode]
    ) -> Tuple[Any, list[Optional[NodeId]]]:
        """Resolves a keyword whose value(s) are already-tracked pipeline parents."""
        if isinstance(parent, list):
            refs = [self._id_for_pipeline_node(ele) for ele in parent]
            return refs, refs
        ref = self._id_for_pipeline_node(parent)
        return ref, [ref]

    def _id_for_pipeline_node(self, pl_node: PipelineNode) -> Optional[NodeId]:
        key = node_to_string(pl_node.ast_node)
        return self._key_to_id_mapping.get(key)

    def _resolve_literal_keyword(self, node: PipelineCallNode, keyword: str) -> Tuple[Any, list[NodeId]]:
        """Resolves a keyword that has no tracked pipeline parent (a literal/const)."""
        try:
            raw_value = node.kwargs.get_const(keyword)
            references: list[NodeId] = list()
            value = raw_value
        except:
            raw_value = node.kwargs.get(keyword)
            references_, value = self._parameter_to_value(raw_value)
            references = list(references_) if references_ is not None else list()
        if references:
            for reference in references:
                self._backfill_constant_value(node, keyword, reference)
        return value, references

    def _backfill_constant_value(self, node: PipelineCallNode, keyword: str, reference: NodeId) -> None:
        """HACK: if the referenced name node has no references of its own, it's
        likely just a constant, so store that constant directly on the node.
        This can't be done in `_extract_from_name`, since it has no access to
        the enclosing `kwargs` object.
        """
        referenced_node = self._nodes[reference]
        if len(referenced_node[_REFERENCES_KEY]) != 0:
            return
        try:
            referenced_node[_VALUE_KEY] = node.kwargs.get_const(keyword)
        except Exception:
            # Best effort only.
            pass

    def _extract_from_subscript(self, node: PipelineCallNode) -> JSONDict:
        return self._extract_from_call(node)

    def _extract_from_name(self, node: PipelineNode) -> JSONDict:
        references = [self._key_to_id_mapping[str(parent)] for parent in node.parents]
        return {_REFERENCES_KEY: references}

    def _extract_from_assignname(self, node: PipelineNode) -> JSONDict:
        return self._extract_from_name(node)

    def _extract_from_const(self, node: PipelineNode) -> JSONDict:
        if not isinstance(node.ast_node, nodes.Const):
            raise TypeError(f"Expected nodes.Const for node.ast_node, received {type(node.ast_node)}")
        return {_VALUE_KEY: node.ast_node.value}

    def _extract_from_list(self, node: PipelineNode) -> JSONDict:
        if not isinstance(node.ast_node, nodes.List):
            raise TypeError(f"Expected nodes.List for node.ast_node, received {type(node.ast_node)}")
        # TODO: Right now, we don't support non-constant values.
        if not all(isinstance(ele, nodes.Const) for ele in node.ast_node.elts):
            raise NotImplementedError("List with non-constant elements is not supported.")
        elements = [ele.value for ele in node.ast_node.elts]  # type: ignore
        return {_ELEMENTS_KEY: elements}

    def _extract_from_broken_node(self, node: BrokenPipelineNode) -> JSONDict:
        return {_IS_BROKEN_NODE_KEY: True, _REASON_KEY: node.reason}

    # ------------------------------------------------------------------ #
    # Parameter/value helpers
    # ------------------------------------------------------------------ #

    def _parameter_to_value(
        self, node: nodes.NodeNG | Sequence[nodes.NodeNG]
    ) -> Tuple[Optional[Sequence[NodeId]], Any]:
        if isinstance(node, list):
            return self._sequence_parameter_to_value(node)
        if isinstance(node, nodes.List):
            return self._sequence_parameter_to_value(node.elts)
        is_reference, value = self._resolve_single_parameter(node)
        return ([value] if is_reference else None), value

    def _sequence_parameter_to_value(
        self, elements: Sequence[nodes.NodeNG]
    ) -> Tuple[Optional[list[NodeId]], list[Any]]:
        resolved = [self._resolve_single_parameter(ele) for ele in elements]
        references = [ref for is_ref, ref in resolved if is_ref] or None
        values = [value for _, value in resolved]
        return references, values

    def _resolve_single_parameter(self, node: nodes.NodeNG) -> Tuple[bool, Any]:
        if isinstance(node, nodes.Const):
            return False, node.value
        key = node_to_string(node)
        if key not in self._key_to_id_mapping:
            logger.warning(f"Could not find ID for semantic key: {key}")
            return False, None
        return True, self._key_to_id_mapping[key]


def _validate_json_kwargs(json_kwargs: dict) -> None:
    """Fails fast if `json_kwargs` are not valid keyword arguments for `json.dumps`."""
    try:
        json.dumps({"test_value": [{"inner_test_value": 1}]}, **json_kwargs)
    except (TypeError, ValueError) as ex:
        raise DilleException(f"Passed Json keyword arguments are invalid: {json_kwargs}") from ex
