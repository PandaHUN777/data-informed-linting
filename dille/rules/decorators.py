from typing import Callable, Iterable, Optional, Sequence, Tuple

from dille.rules.rule import Rule


def rule(*, rule_id: str, api_endpoint: str, tags: Optional[Sequence[str]] = None):
    """Stateless decorator used across any number of rule files."""

    def __rule_wrapper(func: Callable[..., bool]) -> Callable[..., bool]:
        rule_tags = set() if tags is None else set(tags)
        new_rule = Rule(
            id=rule_id,
            name=func.__name__,
            api_endpoint=api_endpoint,
            evaluator=func,
            tags=rule_tags,
            # Extracting the description from the doc is a lot cleaner
            # than grabbing it from a string parameter.
            # TODO: We might want to remove parameter info etc. using regex.
            description=func.__doc__,
        )
        _tattoo_evaluator_with_rules(func, new_rule)
        return func

    return __rule_wrapper


def multi_rule(*, rule_id: str, api: str, endpoints: Iterable[str], tags: Optional[Sequence[str]] = None):
    """Stateless decorator used across any number of rule files."""

    def __multi_rule_wrapper(func: Callable[..., bool]):
        rule_tags = set() if tags is None else set(tags)
        new_rules = list()
        # NOTE: The numeric suffix of the generated rule IDs is not stable: when `endpoints` is a set
        # (e.g., the frozensets in `sklearn_endpoint_sets`), its iteration order depends on string hash
        # randomization, so `RULE-ID-N` can refer to a different endpoint between runs. This is by design;
        # rule IDs only need to be unique within a run. Select or reference these rules by their prefix
        # (`rule_id`), never by a full suffixed ID.
        for idx, endpoint in enumerate(endpoints, start=1):
            rule_endpoint = ".".join((api, endpoint))
            new_rule = Rule(
                id=f"{rule_id}-{idx}",
                name=func.__name__,
                api_endpoint=rule_endpoint,
                evaluator=func,
                tags=rule_tags,
                description=func.__doc__,
            )
            new_rules.append(new_rule)
        _tattoo_evaluator_with_rules(func, new_rules)
        return func

    return __multi_rule_wrapper


_RULE_ATTR = "__dille_rule_meta"


def get_rules_from_object(func) -> Tuple[Rule, ...] | None:
    guarantees = getattr(func, _RULE_ATTR, None)
    return guarantees


def _tattoo_evaluator_with_rules(func, rule: Rule | Iterable[Rule]):
    if isinstance(rule, Rule):
        rule = (rule,)
    rule = tuple(rule)
    setattr(func, _RULE_ATTR, rule)
