from collections.abc import Mapping
import logging
from typing import Tuple, Optional

import astroid.nodes as nodes

# TODO: remove the use of `SUBSCRIPT_NAME_FORMAT` here and move the formatting to the name module `name` instead.
from dille.astroid.name import resolve_named_object, SUBSCRIPT_NAME_FORMAT
from dille.astroid.node_timestamp import get_timestamp_from
from dille.astroid.astroid_command_helper import AstroidCommandHelper
from dille.util.command_helper import CommandResolverException
from dille.exceptions.dille_not_implemented import DilleNotImplementedError
from dille.properties.property_container import PropertyContainer
from dille.exceptions.dille_exception import DilleException

logger = logging.getLogger(__name__)


class DataTrace:
    def __init__(self, node: nodes.NodeNG):
        self._node = node
        self._trace = dict()

    def add_timestamp(self, node: nodes.NodeNG):
        timestamp = get_timestamp_from(node)
        if timestamp in self._trace:
            # TODO: This breaks when assigning to a tuple.
            raise ValueError(f"Duplicate timestamp {timestamp}.")
        self._trace[timestamp] = PropertyContainer(node)

    def get_properties_at(self, node: nodes.NodeNG, timestamp: Optional[int] = None) -> PropertyContainer | None:
        if isinstance(node, nodes.AssignName):
            e = 1
        else:
            e = 0
        if timestamp is None:
            timestamp = get_timestamp_from(node)
        last_t = None
        for t in self._trace.keys():
            # NOTE: This assumption (>) is highly dependent on the granularity of time.
            if (t - e) >= timestamp:
                break
            last_t = t
        if last_t is None:
            return None
        trace = self._trace[last_t]
        return trace

    def get_node_at(self, node: nodes.NodeNG, timestamp: Optional[int] = None) -> nodes.NodeNG | None:
        props = self.get_properties_at(node, timestamp=timestamp)
        if props is None:
            return None
        prop_node = props._node
        return prop_node

    def get_node(self) -> nodes.NodeNG:
        return self._node


class DataTracer:
    def __init__(self):
        self._data = dict()
        self._add_trace_for = AstroidCommandHelper(self, command_prefix="_add_trace_for_")
        self._get_trace_of = AstroidCommandHelper(self, command_prefix="_get_trace_of_")

    def add_trace_from_key(self, key: str | Tuple[str, ...], node: nodes.NodeNG, overwrite: bool = False) -> DataTrace:
        if isinstance(key, str):
            key = (key,)
        if key in self._data and not overwrite:
            trace = self._get_trace_with_key(key)
            return trace
        trace = DataTrace(node)
        self._data[key] = trace
        return trace

    def _add_trace_for_name(self, name_node: nodes.Name):
        # NOTE: We assume there's only one. i.e., we ignore `del` clauses for now.
        _name = name_node.name
        if _name in self._data:
            raise ValueError(f"Duplicate assignname {name_node}")
        trace = self.add_trace_from_key(_name, name_node)
        self._add_properties_at(name_node)
        return trace

    def _add_trace_for_assignname(self, assign_name_node: nodes.AssignName) -> DataTrace:
        trace = self._add_trace_for_name(assign_name_node)
        return trace

    def _add_trace_for_subscript(self, subscript_node: nodes.Subscript) -> DataTrace:
        key = resolve_named_object(subscript_node)
        trace = self.add_trace_from_key(key, subscript_node)
        self._add_properties_at(subscript_node)
        return trace

    def _add_trace_for_tuple(self, tuple: nodes.Tuple):
        traces = list()
        for ele in tuple.elts:
            res = self._add_trace_for(ele)
            traces.append(res)
        return traces

    def add_trace(self, target_node: nodes.Name | nodes.AssignName | nodes.Subscript | nodes.Tuple) -> DataTrace | None:
        trace = self._add_trace_for(target_node)
        return trace

    def _get_trace_with_key(self, key: Tuple[str, ...]) -> DataTrace:
        try:
            trace = self._data[key]
        except Exception as ex:
            raise DilleException(f"Could not find trace for key {key}", ex)
        return trace

    def _get_trace_of_name(self, name: nodes.Name) -> DataTrace:
        name_ = name.name
        key = (name_,)
        trace = self._get_trace_with_key(key)
        return trace

    def _get_trace_of_assignname(self, assign_name: nodes.AssignName):
        trace = self._get_trace_of_name(assign_name)
        return trace

    def _get_trace_of_subscript(self, subscript: nodes.Subscript) -> DataTrace | Mapping[Tuple[str], DataTrace]:
        if isinstance(subscript.slice, nodes.Const):
            key = resolve_named_object(subscript)
            trace = self._get_trace_with_key(key)
        elif isinstance(subscript.slice, nodes.List):
            if any(not isinstance(ele, nodes.Const) for ele in subscript.slice.elts):
                raise DilleException("All elements in subscript list must be Const")
            base_key = resolve_named_object(subscript.value)
            keys = ((*base_key, SUBSCRIPT_NAME_FORMAT.format(ele.value)) for ele in subscript.slice.elts)
            trace = {key: self._get_trace_with_key(key) for key in keys}
        else:
            raise DilleNotImplementedError("Getting subscript trace with slice", subscript.slice)
        return trace

    def get_trace(
        self, node: nodes.NodeNG, raise_on_unsupported_node_type=True
    ) -> DataTrace | Mapping[Tuple[str], DataTrace] | None:
        try:
            trace = self._get_trace_of(node)
        except CommandResolverException as ex:
            if raise_on_unsupported_node_type:
                raise ex
            else:
                logger.warning(f"Provided node type '{type(node)}' for trace request is not supported.")
                return None
        return trace

    def get_trace_from_key(self, key: str | Tuple[str]) -> DataTrace | None:
        if isinstance(key, str):
            key = (key,)
        if key not in self._data:
            return None
        trace = self._data[key]
        return trace

    def _add_properties_at(self, node: nodes.NodeNG):
        trace: DataTrace = self._get_trace_of(node)
        trace.add_timestamp(node)
