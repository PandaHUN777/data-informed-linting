from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from dille.astroid_tools.call_name_resolver import CallNameResolver
    from dille.astroid_tools.kwargs.node_kwarg_resolver import NodeKwargResolver
    from dille.base.dataset_api_conflict_checker_config import DatasetApiConflictCheckerConfig
    from dille.guarantees.calculator import GuaranteeCalculator
    from dille.guarantees.guarantee_registry import GuaranteeRegistry
    from dille.rules.rule_registry import RuleRegistry
    from dille.tracing.call_tracer import CallTracer
    from dille.tracing.data_tracer import DataTracer
    from dille.tracing.property_resolver import PropertyResolver
    from dille.util.invocation_counter import InvocationCounter


class CheckerState:
    """
    State class with set-once properties.
    """

    def __init__(self):
        self._config = None
        self._data_tracer = None
        self._call_tracer = None
        self._call_name_resolver = None
        self._node_kwarg_resolver = None
        self._property_resolver = None
        self._rule_registry = None
        self._guarantee_registry = None
        self._guarantee_calculator = None
        self._invocation_counter = None

    # --- config ---
    @property
    def config(self) -> "DatasetApiConflictCheckerConfig":
        if self._config is None:
            raise AttributeError("config has not been set yet.")
        config = self._config
        return config

    @config.setter
    def config(self, value: "DatasetApiConflictCheckerConfig"):
        if self._data_tracer is not None:
            raise AttributeError("config can only be set once.")
        self._config = value

    # --- data_tracer ---
    @property
    def data_tracer(self) -> "DataTracer":
        if self._data_tracer is None:
            raise AttributeError("data_tracer has not been set yet.")
        data_tracer = self._data_tracer
        return data_tracer

    @data_tracer.setter
    def data_tracer(self, value: "DataTracer"):
        if self._data_tracer is not None:
            raise AttributeError("data_tracer can only be set once.")
        self._data_tracer = value

    # --- call_tracer ---
    @property
    def call_tracer(self) -> "CallTracer":
        if self._call_tracer is None:
            raise AttributeError("call_tracer has not been set yet.")
        call_tracer = self._call_tracer
        return call_tracer

    @call_tracer.setter
    def call_tracer(self, value: "CallTracer"):
        if self._call_tracer is not None:
            raise AttributeError("call_tracer can only be set once.")
        self._call_tracer = value

    # --- call_name_resolver ---
    @property
    def call_name_resolver(self) -> "CallNameResolver":
        if self._call_name_resolver is None:
            raise AttributeError("call_name_resolver has not been set yet.")
        call_name_resolver = self._call_name_resolver
        return call_name_resolver

    @call_name_resolver.setter
    def call_name_resolver(self, value: "CallNameResolver"):
        if self._call_name_resolver is not None:
            raise AttributeError("call_name_resolver can only be set once.")
        self._call_name_resolver = value

    # --- node_kwarg_resolver ---
    @property
    def node_kwarg_resolver(self) -> "NodeKwargResolver":
        if self._node_kwarg_resolver is None:
            raise AttributeError("node_kwarg_resolver has not been set yet.")
        node_kwarg_resolver = self._node_kwarg_resolver
        return node_kwarg_resolver

    @node_kwarg_resolver.setter
    def node_kwarg_resolver(self, value: "NodeKwargResolver"):
        if self._node_kwarg_resolver is not None:
            raise AttributeError("node_kwarg_resolver can only be set once.")
        self._node_kwarg_resolver = value

    # --- property_resolver ---
    @property
    def property_resolver(self) -> "PropertyResolver":
        if self._property_resolver is None:
            raise AttributeError("property_resolver has not been set yet.")
        property_resolver = self._property_resolver
        return property_resolver

    @property_resolver.setter
    def property_resolver(self, value: "PropertyResolver"):
        if self._property_resolver is not None:
            raise AttributeError("property_resolver can only be set once.")
        self._property_resolver = value

    # --- rule_registry ---
    @property
    def rule_registry(self) -> "RuleRegistry":
        if self._rule_registry is None:
            raise AttributeError("rule_registry has not been set yet.")
        rule_registry = self._rule_registry
        return rule_registry

    @rule_registry.setter
    def rule_registry(self, value: "RuleRegistry"):
        if self._rule_registry is not None:
            raise AttributeError("rule_registry can only be set once.")
        self._rule_registry = value

    # --- guarantee_registry ---
    @property
    def guarantee_registry(self) -> "GuaranteeRegistry":
        if self._guarantee_registry is None:
            raise AttributeError("guarantee_registry has not been set yet.")
        guarantee_registry = self._guarantee_registry
        return guarantee_registry

    @guarantee_registry.setter
    def guarantee_registry(self, value: "GuaranteeRegistry"):
        if self._guarantee_registry is not None:
            raise AttributeError("guarantee_registry can only be set once.")
        self._guarantee_registry = value

    # --- guarantee_calculator ---
    @property
    def guarantee_calculator(self) -> "GuaranteeCalculator":
        if self._guarantee_calculator is None:
            raise AttributeError("guarantee_calculator has not been set yet.")
        guarantee_calculator = self._guarantee_calculator
        return guarantee_calculator

    @guarantee_calculator.setter
    def guarantee_calculator(self, value: "GuaranteeCalculator"):
        if self._guarantee_calculator is not None:
            raise AttributeError("guarantee_calculator can only be set once.")
        self._guarantee_calculator = value

    # --- invocation_counter ---
    @property
    def invocation_counter(self) -> "InvocationCounter":
        if self._invocation_counter is None:
            raise AttributeError("invocation_counter has not been set yet.")
        invocation_counter = self._invocation_counter
        return invocation_counter

    @invocation_counter.setter
    def invocation_counter(self, value: "InvocationCounter"):
        if self._invocation_counter is not None:
            raise AttributeError("invocation_counter can only be set once.")
        self._invocation_counter = value
