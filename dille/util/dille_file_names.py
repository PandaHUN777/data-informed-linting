"""
Formats the names of the files and directories that Dille creates for its inner workings.

A module that creates a file chooses a local name for it (e.g., `"auxiliary.py"` or `"error_log_"`), and passes it
through `dille_file_name`, which turns it into

    [.]dille_v<version>_<local name>

- The name starts with `dille_`, so Dille's files are easy to recognize and to find (e.g., `ls /tmp/dille_*`).
- `v<version>` is the version of Dille that created the file, with every run of characters other than letters and
  digits replaced by an underscore (e.g., `v0_14_1`), so the names of Python files remain valid module names.
- A leading `.` hides files that Dille places next to the user's own files (e.g., the precomputed properties next
  to a dataset).

For temporary files and directories, pass the formatted name of a local name that ends with an underscore as the
`prefix` of `tempfile`, which appends a random token to it (e.g., `dille_v0_14_1_error_log_<random>.log`).

Only names that Dille chooses are formatted, including the default paths in the configuration. Paths that the user
specifies (e.g., in the configuration) are used as they are.
"""

import re

from dille import __version__

_NAME_TAG = "dille"
_SEPARATOR = "_"
_HIDDEN_MARKER = "."
_VERSION_MARKER = "v"
_PATH_SEPARATORS = ("/", "\\")
_NON_ALPHANUMERIC_PATTERN = re.compile(r"[^0-9A-Za-z]+")


def dille_file_name(local_name: str, *, hidden: bool = False, version: str = __version__) -> str:
    """
    Returns `[.]dille_v<version>_<local_name>`, the name of a file or directory that Dille creates. `hidden`
    prepends a dot to hide the file.
    """
    if local_name == "":
        raise ValueError("The local name of a file cannot be empty.")
    if any(separator in local_name for separator in _PATH_SEPARATORS):
        raise ValueError(f"The local name '{local_name}' must be the name of a file, not a path.")
    hidden_marker = _HIDDEN_MARKER if hidden else ""
    version_tag = _format_version(version)
    file_name = f"{hidden_marker}{_NAME_TAG}{_SEPARATOR}{version_tag}{_SEPARATOR}{local_name}"
    return file_name


def _format_version(version: str) -> str:
    """Formats the version such that it can be part of a module name (e.g., `"0.14.1"` becomes `"v0_14_1"`)."""
    sanitized_version = _NON_ALPHANUMERIC_PATTERN.sub(_SEPARATOR, version).strip(_SEPARATOR)
    if sanitized_version == "":
        raise ValueError(f"The version '{version}' does not contain any letters or digits.")
    version_tag = f"{_VERSION_MARKER}{sanitized_version}"
    return version_tag
