"""
Resolves the parsing options of a `pandas.read_csv` call, which the loaders pass on to `pandas.read_csv` so that they
read the dataset like the call does.
"""

from collections.abc import Collection
from typing import Any

from dille.astroid_tools.kwargs.enriched_kwargs import EnrichedKwargs
from dille.astroid_tools.kwargs.util import get_literal
from dille.guarantees.guarantee_not_implemented_error import GuaranteeNotImplementedError

# The file path is resolved by the loaders themselves, as they need it to locate the dataset.
_FILE_PATH_ARGUMENT = "filepath_or_buffer"
# The parsing options that loaders respect. They are limited to basic options that determine the separator, the header,
# the columns, the index, and the encoding of the file.
SUPPORTED_PARSING_OPTIONS = ("sep", "delimiter", "header", "names", "index_col", "usecols", "encoding")


def get_parsing_options(
    kwargs: EnrichedKwargs,
    *,
    supported_options: Collection[str] = SUPPORTED_PARSING_OPTIONS,
) -> dict[str, Any]:
    """
    Resolves the parsing options that the reading call sets explicitly, as keyword arguments for `pandas.read_csv`.
    Options that are not supported raise a `GuaranteeNotImplementedError`, as the loaded dataset would not respect them.
    Options whose values are not literals (also when assigned to a variable) raise a `TypeError`.
    """
    options = dict()
    for keyword in kwargs.keywords():
        if keyword == _FILE_PATH_ARGUMENT or kwargs.is_default_kwarg(keyword=keyword):
            continue
        if keyword not in supported_options:
            raise GuaranteeNotImplementedError(
                f"The parsing option {keyword!r} of `pandas.read_csv` is not supported; "
                f"supported options are {list(supported_options)}"
            )
        options[keyword] = get_literal(kwargs, keyword=keyword)
    return options
