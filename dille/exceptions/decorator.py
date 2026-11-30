import functools
from typing import Type

from dille.exceptions import DilleException


def raise_as_dille_exception(func):
    """
    Simple decorator that wraps raised exceptions
    as a specific exception instead.
    """

    @functools.wraps(func)
    def __raise_as_dille_exception_wrapper(*args, **kwargs):
        try:
            func_result = func(*args, **kwargs)
            return func_result
        except Exception as ex:
            func_name = func.__name__
            raise DilleException(f"Call to `{func_name}` raised an exception: {repr(ex)}.") from ex

    return __raise_as_dille_exception_wrapper


def raise_as(exception: Type[Exception]):
    # TODO: add a parameter such that you can exclude specific arguments (e.g., very long strings).
    # These currently completely clutter the error output.
    def __raise_as_decorator(func):
        """
        Simple decorator that wraps raised exceptions
        as a DilleException instead, making failures
        from this library detectable by type.
        """

        @functools.wraps(func)
        def __raise_as_wrapper(*args, **kwargs):
            try:
                func_result = func(*args, **kwargs)
                return func_result
            except Exception as ex:
                if isinstance(ex, exception):
                    # If it's the desired type already, we just reraise it.
                    raise ex
                raise exception(*args, **kwargs) from ex

        return __raise_as_wrapper

    return __raise_as_decorator
