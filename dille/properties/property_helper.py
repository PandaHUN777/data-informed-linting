from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import logging
from typing import Optional, Any, Tuple

import astroid.nodes as nodes

from dille.guarantees.calculator import GuaranteeCalculator, GuaranteeRequest
from dille.tracing.data_tracer import DataTracer, DataTrace
from dille.tracing.call_tracer import CallTracer
from dille.astroid.node_timestamp import get_root_timestamp
from dille.astroid.name import resolve_named_object, SUBSCRIPT_NAME_FORMAT
from dille.astroid.astroid_command_helper import AstroidCommandHelper
from dille.exceptions.dille_not_implemented import DilleNotImplementedError
from dille.exceptions.dille_exception import DilleException
from dille.config_loading import DatasetApiConflictCheckerConfig
from dille.util.depricated import dille_deprecated

logger = logging.getLogger(__name__)


class CalculatePropertyException(DilleException):
    pass


class NoSuchPropertyException(Exception):
    """
    Custom exception type that indicates that the data required to calculate
    a property does not exist (e.g., a trace does not exist). This does not
    specify an issue by itself and is likely related to a problem somewhere
    else (e.g., the function where we should have added the trace).
    """


@dataclass
class CalculatePropertyContext:
    # TODO: This should be frozen, as there is no reason to ever change inner values.
    property_name: str
    node_idx: Optional[int] = None
    column_name: Optional[str] = None

    def __post_init__(self):
        if self.property_name is None or len(self.property_name) == 0:
            raise Exception("Property name cannot be None and must be non-empty.")
        if self.node_idx is not None and self.node_idx < 0:
            raise Exception("If node_idx is not None, it must be greater or equal to zero.")

    @staticmethod
    def from_context(
        context: "CalculatePropertyContext", node_idx: Optional[int] = None, column_name: Optional[str] = None
    ) -> "CalculatePropertyContext":
        node_idx = context.node_idx if node_idx is None else node_idx
        column_name = context.column_name if column_name is None else column_name
        return CalculatePropertyContext(context.property_name, node_idx=node_idx, column_name=column_name)


class PropertyHelper:
    def __init__(
        self,
        data_tracer: DataTracer,
        call_tracer: CallTracer,
        guarantee_calculator: GuaranteeCalculator,
        config: DatasetApiConflictCheckerConfig,
    ):
        self._data_tracer = data_tracer
        self._call_tracer = call_tracer
        self._guarantee_calculator = guarantee_calculator
        self._property_calculator = AstroidCommandHelper(self, command_prefix="_calculate_property_for_astroid_")
        self._property_resolver = AstroidCommandHelper(self, command_prefix="_resolve_property_for_astroid_")
        self._config = config

    def get_properties(
        self,
        node: nodes.NodeNG,
        properties: str | Sequence[str],
        column_name: Optional[str] = None,
        suppress_exception: bool = False,
    ) -> Any | Sequence[Any]:
        """
        Implements the main logic to retrieve properties through the control/data flow.
        The `node` is the object for which the properties are retrieved, `properties` specifies
        what single/multiple properties you want to retrieve, `column_name` for which feature
        in the dataset you want to retrieve the property (if None, we pick the first feature of
        the dataset), and `suppress_exception` allows you to ignore any errors, and just retrieve,
        `None` instead when the retrieval process fails.
        """

        def _get_property(context: CalculatePropertyContext):
            """Helper method to standardize the try-except template."""
            try:
                # TODO: Merge this with `PropertyHelper._resolve_property`; it's duplicate code.
                columns = self._property_resolver.call(node, context=context)
            except (NoSuchPropertyException, DilleNotImplementedError) as ex:
                if suppress_exception:
                    logger.error(("Property calculation raised an exception", context, node, ex))
                    return None
                else:
                    raise CalculatePropertyException("Getting columns raised an exception", node, context, ex)
            return columns

        if column_name is None:
            # We're getting the property with an arbitrary column.
            col_context = CalculatePropertyContext("columns", column_name=None)
            columns: Sequence[str] = _get_property(col_context)  # type: ignore
            column_name = columns[0]

        # Calculated the actual property
        if isinstance(properties, str):
            # Singleton property
            context = CalculatePropertyContext(properties)
            property = _get_property(context)
            return property
        else:
            # List of properties
            all_properties = [None] * len(properties)
            for i, name in enumerate(properties):
                context = CalculatePropertyContext(name)
                property = _get_property(context)
                all_properties[i] = property
            return all_properties

    @dille_deprecated("Use get_prop() instead")
    def get_property(self, node: nodes.NodeNG, prop_name: str) -> Tuple[bool, Any]:
        """
        Implements an error-safe way to access properties,
        if they can be found and calculated. Only use this
        if you want errors to be intercepted.
        """
        context = CalculatePropertyContext(prop_name)
        try:
            prop = self._property_resolver.call(node, context=context)
            return True, prop
        except (NoSuchPropertyException, DilleNotImplementedError) as ex:
            logger.error(("Property calculation raised an exception", context, node, ex))
            return False, None

    @dille_deprecated("Use get_prop() instead")
    def get_property_unsafe(self, node: nodes.NodeNG, prop_name: str, column_name: str | None = None) -> Any:
        context = CalculatePropertyContext(prop_name, column_name=column_name)
        try:
            prop = self._property_resolver.call(node, context=context)
        except Exception as ex:
            raise CalculatePropertyException("Get property unsafe raised an exception", node, context, ex)
        return prop

    @dille_deprecated("Use get_prop() instead")
    def get_property_unsafe_from_any_column(self, node: nodes.NodeNG, prop_name: str) -> Any:
        """
        Helper method for the case where the property can be extracted from
        any column (most commonly the number of rows).
        """
        col_context = CalculatePropertyContext("columns", column_name=None)
        try:
            columns = self._property_resolver.call(node, context=col_context)
        except Exception as ex:
            raise CalculatePropertyException("Getting columns raised an exception", node, col_context, ex)
        first_column = columns[0]
        prop_context = CalculatePropertyContext(prop_name, column_name=first_column)
        try:
            prop = self._property_resolver.call(node, context=prop_context)
        except Exception as ex:
            raise CalculatePropertyException(
                "Get property unsafe from any column raised an exception", node, prop_context, ex
            )
        return prop

    @dille_deprecated("Use get_prop() instead")
    def get_many_properties_unsafe(
        self, node: nodes.NodeNG, prop_names: Sequence[str], column_name: Optional[str] = None
    ) -> Sequence[Any]:
        props = [self.get_property_unsafe(node, prop_name, column_name) for prop_name in prop_names]
        return props

    def _resolve_property(self, node, context: CalculatePropertyContext) -> Any:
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
        try:
            prop = self._property_resolver.call(node, context=context)
        except Exception as ex:
            raise CalculatePropertyException("Resolve property raised an exception", node, context, ex)
        return prop

    def _resolve_property_for_astroid_name(self, name_node: nodes.Name, context: CalculatePropertyContext) -> Any:
        # Gets the trace
        trace = self._data_tracer.get_trace(name_node)
        if trace is None:
            raise NoSuchPropertyException("Could not find trace for node", name_node, context)
        if not isinstance(trace, DataTrace):
            raise DilleNotImplementedError("Received unsupported type", trace)
        # Gets the properties
        # NOTE: We use the root's lineno, as multiline statements like `a = \n f(a)`
        # would otherwise return the same assignment, causing a recursive loop. The
        # root statement would have a lower lineno than the name node.
        timestamp = get_root_timestamp(name_node)
        properties = trace.get_properties_at(name_node, timestamp=timestamp)
        if properties is None:
            raise NoSuchPropertyException("Could not find properties for node", name_node, context)
        prop_key = (context.column_name, context.node_idx, context.property_name)
        if prop_key in properties:
            # Gets cached properties
            prop = properties[prop_key]
        else:
            # Calculates the properties and caches them.
            prop = self._calculate_property(name_node, trace, context)
            properties[prop_key] = prop
        return prop

    def _resolve_property_for_astroid_subscript(
        self, subscript_node: nodes.Subscript, context: CalculatePropertyContext
    ) -> Any:
        if not isinstance(subscript_node.slice, (nodes.Const, nodes.List)):
            raise DilleNotImplementedError("Cannot resolve subscript for slice type", subscript_node.slice)

        trace = self._data_tracer.get_trace(subscript_node)
        if trace is None:
            raise NoSuchPropertyException("Could not find trace for node", subscript_node, context)

        # Finds the trace that's relevant to this node.
        if isinstance(trace, Mapping):
            if context.column_name is None:
                raise DilleException("context.column_name cannot be None when trace is Mapping")
            if not isinstance(subscript_node, nodes.Subscript):
                raise DilleException(f"Expected astroid.nodes.Subscript, got {type(subscript_node)}")
            base_key = resolve_named_object(subscript_node.value)
            key = SUBSCRIPT_NAME_FORMAT.format(context.column_name)
            key = (*base_key, key)
            if key not in trace:
                raise NoSuchPropertyException("Could not find trace for node", subscript_node, context)
            trace = trace[key]

        # NOTE: We use the root's lineno, as multiline statements like `a = \n f(a)`
        # would otherwise return the same assignment, causing a recursive loop. The
        # root statement would have a lower lineno than the name node.
        timestamp = get_root_timestamp(subscript_node)
        properties = trace.get_properties_at(subscript_node, timestamp=timestamp)
        if properties is None:
            # If it doesn't have properties, it's parent object might.
            parent = subscript_node.value
            if not isinstance(parent, nodes.Name):
                raise DilleNotImplementedError("Cannot get properties for type", parent)
            if context.column_name is None and not isinstance(subscript_node.slice, nodes.Const):
                raise DilleNotImplementedError(
                    "Cannot resolve property without specified column with slice type", subscript_node.slice
                )
            if context.column_name is None:
                context.column_name = subscript_node.slice.value
            prop = self._resolve_property(parent, context)
        else:
            # If it has its own properties, we either get them from
            # cache, or we calculate them.
            prop_key = (context.column_name, context.node_idx, context.property_name)
            if prop_key in properties:
                prop = properties[prop_key]
            else:
                prop = self._calculate_property(subscript_node, trace, context)
                properties[prop_key] = prop
        return prop

    def _calculate_property(self, node: nodes.NodeNG, trace: DataTrace, context: CalculatePropertyContext):
        """
        Helper method to calculate a property by recursively calculating/resolving
        the property from its source.

        Simplified, the difference between "resolving" and "calculating" is that,
        given an assignment `a = b`, resolving it looks at `a` whereas calculating
        it looks at `b`. Here, resolving tries to find such an assignment given a
        name `c`, finding its trace and looking for its cached properties, and only
        triggers the calculation process if there is no cached entry.
        """
        # Finds the source
        last_prop = trace.get_properties_at(node)
        if last_prop is None:
            raise NoSuchPropertyException("Could not find properties for node", node, context)
        assign_node = last_prop._node.parent
        node_idx = None
        if isinstance(assign_node, nodes.Tuple):
            node_idx = assign_node.elts.index(last_prop._node)
            assign_node = assign_node.parent
        if not isinstance(assign_node, (nodes.Assign, nodes.AssignName, nodes.AssignAttr)):
            raise DilleNotImplementedError("Node is not an assignment", node)

        # Finds source call
        inner_context = CalculatePropertyContext.from_context(context, node_idx=node_idx)
        prop = self._property_calculator.call(assign_node.value, context=inner_context)
        return prop

    def _calculate_property_for_astroid_call(self, call_node: nodes.Call, context: CalculatePropertyContext) -> Any:
        request = GuaranteeRequest(
            call_node=call_node,
            property_helper=self,
            property_name=context.property_name,
            output_idx=context.node_idx,
            target_column=context.column_name,
            config=self._config,
        )
        prop = self._guarantee_calculator.calculate(request)
        return prop

    def _calculate_property_for_astroid_subscript(
        self, subscript_node: nodes.Subscript, context: CalculatePropertyContext
    ) -> Any:
        if not isinstance(subscript_node.slice, (nodes.Const, nodes.List)):
            raise DilleNotImplementedError("Slice is not an instance of List/Const", subscript_node.slice)

        if isinstance(subscript_node.slice, nodes.List) and context.column_name is not None:
            if not all(isinstance(ele, nodes.Const) for ele in subscript_node.slice.elts):
                raise DilleNotImplementedError("Slice element is not Const", subscript_node.slice)
            if all(context.column_name != ele.value for ele in subscript_node.slice.elts):
                raise DilleException("Specified column is not present in slice.")
            column = context.column_name
        elif (
            isinstance(subscript_node.slice, nodes.List)
            and context.column_name is None
            and len(subscript_node.slice.elts) == 1
        ):
            column = subscript_node.slice.elts[0]
            if not isinstance(column, nodes.Const):
                raise DilleNotImplementedError("Singleton slice element is not a Const", subscript_node.slice)
            column = column.value
        elif isinstance(subscript_node.slice, nodes.Const):
            column = subscript_node.slice.value
        elif context.column_name is None and isinstance(subscript_node.slice, nodes.List):
            if any(not isinstance(ele, nodes.Const) for ele in subscript_node.slice.elts):
                raise DilleException("Combined slice elements must be Const")
            # TODO: I'm not sure if adding edge-cases like is the right thing to do.
            # Limiting it to columns is probably alright as that's intrinsic to the astroid object.
            if context.property_name == "columns":
                columns = [ele.value for ele in subscript_node.slice.elts]
                return columns
            elif context.property_name == "column_count":
                column_count = len(subscript_node.slice.elts)
                return column_count
            raise DilleNotImplementedError(
                "No support when slice is astroid.nodes.List without specified column_name", subscript_node, context
            )
        else:
            raise DilleNotImplementedError("Cannot resolve unsupported slice type", subscript_node.slice)

        base_key = resolve_named_object(subscript_node.value)
        col_key = SUBSCRIPT_NAME_FORMAT.format(column)
        col_key = (*base_key, col_key)
        trace = self._data_tracer.get_trace_from_key(col_key)
        if trace is None:
            raise NoSuchPropertyException("Could not find trace for node", subscript_node, context)
        inner_context = CalculatePropertyContext.from_context(context, column_name=column)
        # HACK: We resolve the property from the subscript node. This is a bit of a hack, but it works for now.
        prop = self._resolve_property(subscript_node, inner_context)
        return prop

    def _calculate_property_for_astroid_name(self, name_node: nodes.Name, context: CalculatePropertyContext) -> Any:
        # This happens with statements like `var_a = var_b`
        # We essentially just forward the request, but use the other name.
        new_context = CalculatePropertyContext.from_context(context=context)
        prop = self._resolve_property(name_node, new_context)
        return prop
    
