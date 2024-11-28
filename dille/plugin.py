"""Main module for the plugin."""

import logging

from dille.checkers.dataset_api_conflict import DatasetApiConflict

logging.basicConfig()
logger = logging.getLogger(__name__)


def register(linter):
    linter.register_checker(DatasetApiConflict(linter))
