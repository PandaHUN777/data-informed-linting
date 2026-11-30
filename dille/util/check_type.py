from typing import Any, Tuple, Type, get_origin, overload


@overload
def check_type[T](obj: Any, expected: Type[T]) -> T: ...


@overload
def check_type[T1, T2](obj: Any, expected: Tuple[Type[T1], Type[T2]]) -> T1 | T2: ...


@overload
def check_type[T1, T2, T3](obj: Any, expected: Tuple[Type[T1], Type[T2], Type[T3]]) -> T1 | T2 | T3: ...


@overload
def check_type[T1, T2, T3, T4](obj: Any, expected: Tuple[Type[T1], Type[T2], Type[T3], Type[T4]]) -> T1 | T2 | T3 | T4: ...


@overload
def check_type[T1, T2, T3, T4, T5](
    obj: Any, expected: Tuple[Type[T1], Type[T2], Type[T3], Type[T4], Type[T5]]
) -> T1 | T2 | T3 | T4 | T5: ...


@overload
def check_type(obj: Any, expected: Type | tuple[Type, ...]) -> Any: ...


def check_type(obj: Any, expected: Type | tuple[Type, ...]) -> Any:
    """
    Helper method that checks the type of the object, somewhat reducing the boilerplate code
    required to do so. This quite helpful when you known that the returned object's type is
    more specific than the called method's signature suggests.

    _Please note:_ If the type you inject is a parametrized generic (e.g., `list[MyObject]`),
    only the base type (in this case, `list`) is tested, which means that the inner type is
    completely different from what you specified.
    """

    if not isinstance(expected, tuple):
        expected = (expected,)

    base_types = (get_origin(ele) for ele in expected)
    tested = tuple(
        original_type if base_type is None else base_type for base_type, original_type in zip(base_types, expected, strict=True)
    )

    if not isinstance(obj, tested):
        raise TypeError(f"Expected {expected}, received {type(obj)}")
    return obj
