"""Main module for the Pylint plugin."""

import logging
from typing import TYPE_CHECKING, Any, Mapping, Optional

if TYPE_CHECKING:
    from pylint.lint import PyLinter

from dille.base.config_loading import load_config
from dille.base.dataset_api_conflict_checker import DatasetApiConflictChecker

logger = logging.getLogger(__name__)


# TODO: Using dille as a Pylint plugin (`pylint --load-plugins=dille`) will be deprecated. In plugin mode,
# Pylint parses the original source directly, so the AST preprocessing in `dille.ast_transformation.old`
# that the checker relies on (import expansion, call argument extraction, etc.) never runs, and most rules
# silently fail to resolve or evaluate. Use `dille analyze` / `dille.api.analyze` instead. Note that
# `register` is also used internally by `dille.api`, so it must keep working after plugin mode is dropped.
def register(linter: "PyLinter", preloaded_config: Optional[Mapping[str, Any]] = None) -> None:
    config = load_config(preloaded_config=preloaded_config)
    checker = DatasetApiConflictChecker(linter=linter, config=config)
    linter.register_checker(checker)
    logger.info("Successfully registered dille to pylint.")
