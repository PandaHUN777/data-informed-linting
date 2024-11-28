"""Plugin for the pylint package which allows static code analysis on data science code."""
from __future__ import absolute_import

import sys

from dille import plugin

if sys.version_info < (3,):
    raise DeprecationWarning("Python 2 is not supported.")

register = plugin.register  # pylint: disable=invalid-name
