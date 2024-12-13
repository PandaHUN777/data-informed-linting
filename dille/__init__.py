"""Plugin for the pylint package which allows static code analysis on data science code."""
from __future__ import absolute_import

import sys

from dille import plugin, config

__version__ = "0.1.0"

if sys.version_info < (3,):
    raise DeprecationWarning("Python 2 is not supported.")

register = plugin.register  # pylint: disable=invalid-name

config.initialize()
