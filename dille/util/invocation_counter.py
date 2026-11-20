import json
import logging
import os
from copy import deepcopy
from pathlib import Path

logger = logging.getLogger(__name__)

RULE_INVOCATION = "rule"
GUARANTEE_INVOCATION = "guarantee"

_InvocationCounts = dict[str, dict[str, dict[str, int]]]


class InvocationCounter:
    """
    Counts how often entries (e.g., rules or guarantees) are invoked during an analysis,
    separating invocations that raised an error from those that did not.
    Counts are grouped by an arbitrary invocation type (e.g., `"rule"` or `"guarantee"`)
    and then by entry ID.
    """

    def __init__(self) -> None:
        self._counts: _InvocationCounts = dict()

    def count(self, invocation_type: str, entry_id: str, *, failed_with_error: bool) -> None:
        """Registers a single invocation of the entry with `entry_id` of the given `invocation_type`."""
        type_counts = self._counts.setdefault(invocation_type, dict())
        entry_counts = type_counts.setdefault(entry_id, dict(failed_with_error=0, no_error=0))
        outcome_key = "failed_with_error" if failed_with_error else "no_error"
        entry_counts[outcome_key] += 1

    def to_dict(self) -> _InvocationCounts:
        counts = deepcopy(self._counts)
        return counts

    def write(self, output_path: Path) -> None:
        """Writes the invocation counts to `output_path` as JSON."""
        logger.info(f"Writing invocation counts to {output_path}")
        os.makedirs(output_path.parent, exist_ok=True)
        with open(output_path, "w+", encoding="utf-8") as output_file:
            json.dump(self._counts, output_file, indent=4, sort_keys=True)
