import logging
from collections.abc import Sequence
from dataclasses import dataclass
from functools import cache
from typing import Any, Optional, Tuple, overload, Type

import astroid.nodes as nodes

from dille.astroid_tools.astroid_command_helper import AstroidCommandHelper
from dille.astroid_tools.astroid_exception import DilleAstroidNodeException
from dille.astroid_tools.node_timestamp import get_root_timestamp
from dille.astroid_tools.types import AstroidName
from dille.base.checker_state import CheckerState
from dille.exceptions.decorator import raise_as
from dille.guarantees.calculator import GuaranteeRequest
from dille.tracing.data_tracer import DataTrace, format_as_subscript
from dille.util.check_type import check_type

logger = logging.getLogger(__name__)


class PropertyResolverError(DilleAstroidNodeException):
    """Exception that's raise when property resolution failed."""


@dataclass(kw_only=True, frozen=True)
class _Property:
    name: str
    value: Any


@dataclass(kw_only=True, frozen=True)
class _CalculatePropertyContext:
    node: nodes.NodeNG
    property_name: str
    node_idx: Optional[int] = None
    column_name: Optional[str] = None

    def __post_init__(self):
        if self.property_name is None or len(self.property_name) == 0:
            raise Exception("Property name cannot be None and must be non-empty.")
        if self.node_idx is not None and self.node_idx < 0:
            raise Exception("If node_idx is not None, it must be greater or equal to zero.")

    def __hash__(self) -> int:
        if isinstance(self.property_name, str):
            frozen_props = [self.property_name]
        frozen_props = frozenset(frozen_props)
        key = (id(self.node), frozen_props, self.node_idx, self.column_name)
        key = hash(key)
        return key

    def __eq__(self, value: object) -> bool:
        eq = hash(self) == hash(value)
        return eq

    def get_property_key(self) -> Tuple[str | int | None, ...]:
        key = (self.column_name, self.node_idx, self.property_name)
        return key


COLUMNS_NAME = "columns"


class PropertyResolver(AstroidCommandHelper[_Property]):
    def __init__(self, state: CheckerState):
        self._state = state
        super().__init__(invoker=self, command_prefix="_resolve_property_for_")

    @overload
    def get_property(
        self,
        node: nodes.NodeNG,
        property: str,
        column_name: Optional[str] = None,
        *,
        with_any_column: bool = False
    ) -> Any:
        ...

    @overload
    def get_property[T](
        self,
        node: nodes.NodeNG,
        property: str,
        column_name: Optional[str] = None,
        *,
        prop_type: Type[T],
        with_any_column: bool = False
    ) -> T: ...

    @overload
    def get_property[T1, T2](
        self,
        node: nodes.NodeNG,
        property: str,
        column_name: Optional[str] = None,
        *,
        prop_type: tuple[Type[T1], Type[T2]],
        with_any_column: bool = False
    ) -> tuple[T1, T2]: ...

    @overload
    def get_property[T1, T2, T3](
        self,
        node: nodes.NodeNG,
        property: str,
        column_name: Optional[str] = None,
        *,
        prop_type: tuple[Type[T1], Type[T2], Type[T3]],
        with_any_column: bool = False
    ) -> tuple[T1, T2, T3]: ...

    @overload
    def get_property[T1, T2, T3, T4](
        self,
        node: nodes.NodeNG,
        property: str,
        column_name: Optional[str] = None,
        *,
        prop_type: tuple[Type[T1], Type[T2], Type[T3], Type[T4]],
        with_any_column: bool = False
    ) -> tuple[T1, T2, T3, T4]: ...

    @overload
    def get_property(
        self,
        node: nodes.NodeNG,
        property: str,
        column_name: Optional[str] = None,
        *,
        prop_type: Optional[Type | tuple[Type, ...]] = None,
        with_any_column: bool = False
    ) -> Any | tuple[Any]: ...

    def get_property(
        self,
        node: nodes.NodeNG,
        property: str,
        column_name: Optional[str] = None,
        *,
        prop_type: Optional[Type | tuple[Type, ...]] = None,
        with_any_column: bool = False
    ) -> Any | tuple[Any]:
        column_name = self._resolve_column_name(node, with_any_column, column_name)
        context = _CalculatePropertyContext(node=node, property_name=property, node_idx=None, column_name=column_name)
        prop = self._resolve_property(context)
        prop_value = prop.value
        if prop_type is not None:
            prop_value = check_type(prop_value, prop_type)
        return prop_value

    @overload
    def get_properties(
        self,
        node: nodes.NodeNG,
        properties: Sequence[str],
        column_name: Optional[str] = None,
        *,
        with_any_column: bool = False,
    ) -> tuple[Any, ...]: ...

    @overload
    def get_properties[T1, T2](
        self,
        node: nodes.NodeNG,
        properties: Sequence[str],
        column_name: Optional[str] = None,
        *,
        prop_types: tuple[Type[T1], Type[T2]],
        with_any_column: bool = False,
    ) -> tuple[T1, T2]: ...

    @overload
    def get_properties[T1, T2, T3](
        self,
        node: nodes.NodeNG,
        properties: Sequence[str],
        column_name: Optional[str] = None,
        *,
        prop_types: tuple[Type[T1], Type[T2], Type[T3]],
        with_any_column: bool = False,
    ) -> tuple[T1, T2, T3]: ...

    @overload
    def get_properties[T1, T2, T3, T4](
        self,
        node: nodes.NodeNG,
        properties: Sequence[str],
        column_name: Optional[str] = None,
        *,
        prop_types: tuple[Type[T1], Type[T2], Type[T3], Type[T4]],
        with_any_column: bool = False,
    ) -> tuple[T1, T2, T3, T4]: ...

    @raise_as(PropertyResolverError)
    def get_properties(
        self,
        node: nodes.NodeNG,
        properties: Sequence[str],
        column_name: Optional[str] = None,
        *,
        prop_types: Optional[tuple[Type, ...]] = None,
        with_any_column: bool = False,
    ) -> tuple[Any, ...]:
        """
        Implements the main logic to retrieve properties through the control/data flow.
        The `node` is the object for which the properties are retrieved, `properties` specifies
        what single/multiple properties you want to retrieve, `column_name` for which feature
        in the dataset you want to retrieve the property (if None, we pick the first feature of
        the dataset), and `suppress_exception` allows you to ignore any errors, and just retrieve,
        `None` instead when the retrieval process fails.
        """

        if isinstance(properties, str):
            return self.get_property(
                node=node,
                property=properties,
                column_name=column_name,
                with_any_column=with_any_column,
            )
        column_name = self._resolve_column_name(node, with_any_column, column_name)
        all_properties = list()
        for prop in properties:
            context = _CalculatePropertyContext(node=node, property_name=prop, node_idx=None, column_name=column_name)
            prop = self._resolve_property(context)
            all_properties.append(prop.value)
        if prop_types is not None:
            for value, expected_type in zip(all_properties, prop_types, strict=True):
                check_type(value, expected_type)
        return tuple(all_properties)

    def _resolve_column_name(self, node: nodes.NodeNG, with_any_column: bool, column_name: str | None) -> str | None:
        if with_any_column:
            # We're getting the property with an arbitrary (i.e., the first) column.
            col_context = _CalculatePropertyContext(node=node, property_name=COLUMNS_NAME, node_idx=None, column_name=None)
            columns = self._resolve_property(col_context)
            if columns.value is None:
                raise TypeError("columns.value cannot be None.")
            if not isinstance(columns.value, Sequence):
                raise TypeError(f"Expected Sequence for columns.value, received {type(columns.value)}")
            column_name = columns.value[0]
            if not isinstance(column_name, str):
                raise TypeError("column_name must be string, not", type(column_name))
            return column_name
        else:
            # NOTE: If a dataframe property is requested (e.g., the shape), the column name
            # can be none. If a column-name-dependent property is requested, the request will
            # crash eventually, so there's no need to check the value here.
            # if column_name is None:
            # raise TypeError('column_name cannot be None if with_any_column is False.')
            return column_name

    @cache
    def _resolve_property(self, context: _CalculatePropertyContext) -> _Property:
        """
        Helper method to calculate a property from some named object
        by _finding_ where it is assigned, and recursively calculating/resolving
        the property from its source.
        Simplified, the difference between "resolving" and "calculating" is that,
        given an assignment `a = b`, resolving it looks at `a` whereas calculating
        it looks at `b`. Here, resolving tries to find such an assignment given a
        name `c`, finding its trace and looking for its cached properties, and only
        triggers the calculation process if there is no cached entry.
        """
        prop = self.invoke_command(context.node, context=context)
        return prop

    def _resolve_property_for_assignname(self, node: nodes.AssignName, context: _CalculatePropertyContext) -> _Property:
        res = self._resolve_property_for_name(node, context)
        return res

    def _resolve_property_for_name(self, node: AstroidName, context: _CalculatePropertyContext) -> _Property:
        trace = self._state.data_tracer.get_singular_trace(node)

        # Finds the value of the most recent assignment to the requested node.
        timestamp = get_root_timestamp(node)
        last_prop_node = trace.get_properties_at(node, timestamp)
        if last_prop_node is None:
            raise TypeError("last_prop_node cannot be None.")
        if not isinstance(last_prop_node, nodes.AssignName):
            raise TypeError(f"Expected nodes.AssignName for last_prop_node, received {type(last_prop_node)}")
        assigned_value = self._state.data_tracer.resolve_to_assigned_value_node(last_prop_node)
        if assigned_value is None:
            raise TypeError("assigned_value cannot be None.")
        if not isinstance(assigned_value, nodes.NodeNG):
            raise TypeError(f"Expected nodes.NodeNG for assigned_value, received {type(assigned_value)}")

        # We need to know what result we're requesting if
        # the method assigns to a tuple.
        node_idx = None
        if isinstance(last_prop_node.parent, nodes.Tuple | nodes.List):
            node_idx = last_prop_node.parent.elts.index(last_prop_node)

        if isinstance(assigned_value, nodes.Call):
            # Calculates the guarantee.
            request = GuaranteeRequest(
                state=self._state,
                node=assigned_value,
                property_name=context.property_name,
                output_idx=node_idx,
                target_column=context.column_name,
            )
            prop = self._calculate_request(request)
            return prop

        # If we can't calculate it, we continue resolving it.
        # Realistically, this only happens for subscripts.
        new_context = _CalculatePropertyContext(
            node=assigned_value, property_name=context.property_name, node_idx=node_idx, column_name=context.column_name
        )
        prop = self._resolve_property(new_context)
        return prop

    def _resolve_property_for_list(self, node: nodes.List, context: _CalculatePropertyContext) -> _Property:
        prop = self._resolve_property_for_tuple(node, context)
        return prop

    def _resolve_property_for_tuple(self, node: nodes.Tuple | nodes.List, context: _CalculatePropertyContext) -> _Property:
        if context.node_idx is None:
            raise TypeError("context.node_idx cannot be None.")
        if not isinstance(context.node_idx, int):
            raise TypeError(f"Expected int for context.node_idx, received {type(context.node_idx)}")
        source_node = node.elts[context.node_idx]
        if not isinstance(source_node, nodes.NodeNG):
            raise TypeError(f"Expected nodes.NodeNG for source_node, received {type(source_node)}")
        new_context = _CalculatePropertyContext(
            node=source_node, property_name=context.property_name, node_idx=None, column_name=context.column_name
        )
        prop = self._resolve_property(new_context)
        return prop

    def _resolve_property_for_subscript(self, node: nodes.Subscript, context: _CalculatePropertyContext) -> _Property:
        if context.column_name is None:
            # If no column name is specified, some property of the entire dataset
            # is requested (e.g., columns), which must have a corresponding guarantee
            # that we need to calculate.
            prop = self._calculate_from_subscript(node, context)
        else:
            # If a column is specified, the subscript merely acts as an intermediary
            # for which we can continue resolving the property without additional
            # calculations at this point.
            prop = self._resolve_from_subscript(node, context)
        return prop

    def _resolve_from_subscript(self, node: nodes.Subscript, context: _CalculatePropertyContext) -> _Property:
        # We construct a trace key using the specified column.
        if context.column_name is None:
            raise TypeError("context.column_name cannot be None.")
        base_key = self._state.data_tracer.get_singular_key(node.value)
        df_trace = self._state.data_tracer.get_trace_with_key(base_key)
        slice_key = format_as_subscript(context.column_name)
        subscript_key = (*base_key, slice_key)

        # We get the traces corresponding to the subscript node.
        subscript_trace_exists = self._state.data_tracer.trace_exists(subscript_key)
        if not subscript_trace_exists:
            # Question: Is it truly necessary to add these? Wouldn't we just
            # fall back on the base node's trace anyways if it doesn't exist?
            # ---
            # If the trace does't exist, we add one as we need some
            # place to store our properties in the future.
            # Because it does not exist, we know that the specific column
            # was never explictly assigned in the script; hence, the root
            # of the value is the last time that the data frame was assigned.
            if not isinstance(node.value, nodes.Name):
                raise TypeError(f"Expected nodes.Name for node.value, received {type(node.value)}")
            df_name = self._state.data_tracer.resolve_to_canonical_name_node(node.value)
            subscript_keys = self._state.data_tracer.add_trace_with_other_canonical_name(key_node=node, other_node=df_name)
            if not isinstance(subscript_keys, list):
                raise TypeError(f"Expected list for subscript_keys, received {type(subscript_keys)}")
            subscript_traces = [self._state.data_tracer.get_trace_with_key(key) for key in subscript_keys]
            traces = [df_trace, *subscript_traces]
        else:
            subscript_traces = self._state.data_tracer.get_trace_with_key(subscript_key)
            if not isinstance(subscript_traces, DataTrace):
                raise TypeError(f"Expected DataTrace for subscript_traces, received {type(subscript_traces)}")
            traces = [df_trace, subscript_traces]

        # We select the entire dataset's trace and the subscript's,
        # and collect their properties.
        traces = {trace.get_key(): trace for trace in traces}
        df_trace = traces[base_key]
        df_slice_trace = traces[subscript_key]
        df_props = df_trace.get_properties_at(node)
        if df_props is None:
            raise TypeError("df_props cannot be None.")
        if not isinstance(df_props, nodes.NodeNG):
            raise TypeError(f"Expected nodes.NodeNG for df_props, received {type(df_props)}")
        df_slice_props = df_slice_trace.get_properties_at(node)
        # We select the latest properties based on whether they exist.
        if df_slice_props is None:
            latest_props = df_props
        else:
            # If we have both, we grab the most recent one, as an assignment
            # to the complete dataset will also overwrite the slice.
            t_slice = get_root_timestamp(df_slice_props)
            t_df = get_root_timestamp(df_props)
            latest_props = df_slice_props if t_slice >= t_df else df_props

        # If the properties for this node don't exist (i.e., the specific
        # slice wasn't assigned earlier), we continue resolving the property
        # on the parent object.
        new_context = _CalculatePropertyContext(
            node=latest_props, property_name=context.property_name, node_idx=None, column_name=context.column_name
        )
        prop = self._resolve_property(new_context)

        return prop

    def _calculate_from_subscript(self, node: nodes.Subscript, context: _CalculatePropertyContext) -> _Property:
        request = GuaranteeRequest(
            state=self._state,
            node=node,
            property_name=context.property_name,
            output_idx=None,
            target_column=None,
        )
        prop = self._calculate_request(request)
        return prop

    def _calculate_request(self, request: GuaranteeRequest) -> _Property:
        prop = self._state.guarantee_calculator.calculate(request)
        prop = _Property(name=request.property_name, value=prop)
        return prop
