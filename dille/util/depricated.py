import functools
import warnings


def dille_deprecated(message):
    # TODO: remove this with the official python one when we upgrade to Python 3.13+
    def _dille_deprecated_decorator(func):
        @functools.wraps(func)
        def _dille_deprecated_wrapper(*args, **kwargs):
            warnings.warn(message, category=DeprecationWarning, stacklevel=2)
            return func(*args, **kwargs)

        return _dille_deprecated_wrapper

    return _dille_deprecated_decorator
