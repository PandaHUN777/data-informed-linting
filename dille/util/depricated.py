import warnings
import functools

def dille_deprecated(message):
    # TODO: remove this with the official python one when we upgrade to Python 3.13+
    def decorator(func):
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            warnings.warn(
                message,
                category=DeprecationWarning,
                stacklevel=2
            )
            return func(*args, **kwargs)
        return wrapper
    return decorator
