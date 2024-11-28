"""Main module for the plugin."""

from dille.checkers.dataset_api_conflict import DatasetApiConflict


def register(linter):
    linter.register_checker(DatasetApiConflict(linter))
