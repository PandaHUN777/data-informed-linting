from numbers import Real
from typing import Any

import astroid.nodes as nodes

from dille.astroid_tools.kwargs.enriched_kwargs import EnrichedKwargs
from dille.guarantees.calculator import GuaranteeCalculationContext
from dille.guarantees.calculators.sklearn_util import constructor_value_is, get_constructor_kwargs
from dille.guarantees.decorators import multi_guarantee

_RANDOM_OVER_SAMPLER = "imblearn.over_sampling.RandomOverSampler.fit_resample"
_INPUT_PARAMETERS = ("X", "y")
_LABELS_OUTPUT_IDX = 1

# String strategies, mapped to whether they resample (1) the minority class and (2) all other
# classes to the size of the majority class. Resampling the majority class itself is a no-op.
_STRING_STRATEGIES = {
    "auto": (True, True),
    "not majority": (True, True),
    "all": (True, True),
    "minority": (True, False),
    "not minority": (False, True),
}


@multi_guarantee(
    guarantee_id="ROS-0001",
    api_endpoints=(_RANDOM_OVER_SAMPLER,),
    applies_to=("columns", "column_count", "dtype", "hasna"),
)
def random_over_sampler_inherited_properties(context: GuaranteeCalculationContext) -> Any:
    """Resampled rows are copies of input rows, so the schema and missingness are unchanged."""
    return _inherit_from_corresponding_input(context)


@multi_guarantee(
    guarantee_id="ROS-0002",
    api_endpoints=(_RANDOM_OVER_SAMPLER,),
    applies_to=("row_count", "shape"),
)
def random_over_sampler_row_count(context: GuaranteeCalculationContext) -> Any:
    class_counts = _resampled_class_counts(context)
    row_count = sum(class_counts.values())
    if context.property_name == "row_count":
        return row_count
    input_shape = _inherit_from_corresponding_input(context)
    shape = (row_count, *input_shape[1:])
    return shape


@multi_guarantee(
    guarantee_id="ROS-0003",
    api_endpoints=(_RANDOM_OVER_SAMPLER,),
    applies_to=("nunique", "unique", "min", "max"),
    precondition=lambda context: constructor_value_is(context, parameter="shrinkage", expected=None),
)
def random_over_sampler_value_support(context: GuaranteeCalculationContext) -> Any:
    """Without shrinkage, rows are duplicated and every class is retained, so the set of values is unchanged."""
    return _inherit_from_corresponding_input(context)


@multi_guarantee(
    guarantee_id="ROS-0004",
    api_endpoints=(_RANDOM_OVER_SAMPLER,),
    applies_to=("value_counts",),
    precondition=lambda context: context.output_idx == _LABELS_OUTPUT_IDX,
)
def random_over_sampler_label_counts(context: GuaranteeCalculationContext) -> dict[Any, int]:
    class_counts = _resampled_class_counts(context)
    # Keeps the descending-count order of `Series.value_counts`.
    value_counts = dict(sorted(class_counts.items(), key=lambda item: item[1], reverse=True))
    return value_counts


def _inherit_from_corresponding_input(context: GuaranteeCalculationContext) -> Any:
    if context.output_idx is None or context.output_idx not in range(len(_INPUT_PARAMETERS)):
        raise ValueError("RandomOverSampler.fit_resample results must be unpacked into X and y")
    kwargs = context.state.node_kwarg_resolver.get(context.node)
    data = kwargs.get(_INPUT_PARAMETERS[context.output_idx])
    prop = context.state.property_resolver.get_property(
        node=data, property=context.property_name, column_name=context.target_column
    )
    return prop


def _resampled_class_counts(context: GuaranteeCalculationContext) -> dict[Any, int]:
    """Mirrors `imblearn.utils.check_sampling_strategy` for over-samplers."""
    kwargs = context.state.node_kwarg_resolver.get(context.node)
    labels = kwargs.get("y")
    if not isinstance(labels, nodes.NodeNG):
        raise TypeError("RandomOverSampler y input must resolve to an AST node")
    label_counts = context.state.property_resolver.get_property(node=labels, property="value_counts", with_any_column=True)
    class_counts = dict(label_counts)
    strategy = _sampling_strategy(get_constructor_kwargs(context))
    if isinstance(strategy, dict):
        resampled = _resample_with_dict(class_counts, strategy)
    elif isinstance(strategy, str):
        resampled = _resample_with_string(class_counts, strategy)
    elif isinstance(strategy, Real) and not isinstance(strategy, bool):
        resampled = _resample_with_ratio(class_counts, float(strategy))
    else:
        # TODO: Raise `GuaranteeNotImplementedError` instead, or a `ValueError` if this case should not be supported;
        # replace the `NotImplementedError`s in the entire guarantee suite this way for consistency.
        raise NotImplementedError(f"Unsupported RandomOverSampler sampling_strategy: {strategy!r}")
    return resampled


def _sampling_strategy(constructor_kwargs: EnrichedKwargs) -> Any:
    if constructor_kwargs.is_default_kwarg("sampling_strategy"):
        strategy = constructor_kwargs.get_const("sampling_strategy")
        return strategy
    strategy_node = constructor_kwargs.get_value("sampling_strategy")
    if isinstance(strategy_node, nodes.Const):
        strategy = strategy_node.value
        return strategy
    if not isinstance(strategy_node, nodes.Dict):
        # TODO: Raise `GuaranteeNotImplementedError` instead, or a `ValueError` if this case should not be supported;
        # replace the `NotImplementedError`s in the entire guarantee suite this way for consistency.
        raise NotImplementedError("RandomOverSampler requires a statically resolvable sampling_strategy")
    strategy = dict()
    for key, value in strategy_node.items:
        if not isinstance(key, nodes.Const) or not isinstance(value, nodes.Const):
            raise NotImplementedError("RandomOverSampler requires a sampling_strategy dict with constant entries")
        strategy[key.value] = value.value
    return strategy


def _resample_with_dict(class_counts: dict[Any, int], strategy: dict[Any, int]) -> dict[Any, int]:
    resampled = dict(class_counts)
    for label, target in strategy.items():
        if label not in class_counts:
            raise ValueError(f"RandomOverSampler sampling_strategy targets absent class {label!r}")
        if target < class_counts[label]:
            raise ValueError(f"RandomOverSampler cannot reduce class {label!r} to {target} samples")
        resampled[label] = target
    return resampled


def _resample_with_string(class_counts: dict[Any, int], strategy: str) -> dict[Any, int]:
    if strategy not in _STRING_STRATEGIES:
        # TODO: Raise `GuaranteeNotImplementedError` instead, or a `ValueError` if this case should not be supported;
        # replace the `NotImplementedError`s in the entire guarantee suite this way for consistency.
        raise NotImplementedError(f"Unsupported RandomOverSampler sampling_strategy: {strategy!r}")
    resamples_minority, resamples_others = _STRING_STRATEGIES[strategy]
    majority_count = max(class_counts.values())
    minority_count = min(class_counts.values())
    minority_classes = [label for label, count in class_counts.items() if count == minority_count]
    if len(minority_classes) > 1 and resamples_minority != resamples_others and minority_count != majority_count:
        # imblearn picks one of the tied minority classes based on label order, which is not tracked.
        raise NotImplementedError("RandomOverSampler minority class is ambiguous")
    resampled = dict()
    for label, count in class_counts.items():
        is_targeted = resamples_minority if label in minority_classes else resamples_others
        resampled[label] = majority_count if is_targeted else count
    return resampled


def _resample_with_ratio(class_counts: dict[Any, int], ratio: float) -> dict[Any, int]:
    if len(class_counts) != 2:
        raise ValueError("RandomOverSampler supports a float sampling_strategy only for binary targets")
    majority_count = max(class_counts.values())
    majority_class = max(class_counts, key=class_counts.get)
    resampled = dict(class_counts)
    for label, count in class_counts.items():
        if label == majority_class:
            continue
        # Same arithmetic as imblearn, including truncation towards zero.
        added = int(majority_count * ratio - count)
        if added <= 0:
            raise ValueError("RandomOverSampler sampling_strategy would remove samples from the minority class")
        resampled[label] = count + added
    return resampled
