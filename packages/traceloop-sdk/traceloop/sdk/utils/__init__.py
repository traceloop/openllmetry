import asyncio.coroutines
import inspect

# Before inspect.markcoroutinefunction (Python 3.12), libraries such as asgiref
# marked sync callables that return awaitables with this attribute.
# asyncio.iscoroutinefunction honours it and inspect.iscoroutinefunction does
# not, so is_coroutine_function checks it too.
_LEGACY_COROUTINE_MARKER = getattr(asyncio.coroutines, "_is_coroutine", None)


def is_coroutine_function(func) -> bool:
    """Same answer as the deprecated asyncio.iscoroutinefunction, without its
    DeprecationWarning on Python 3.14+: inspect.iscoroutinefunction, plus the
    legacy _is_coroutine marker."""
    if inspect.iscoroutinefunction(func):
        return True
    return (
        _LEGACY_COROUTINE_MARKER is not None
        and getattr(func, "_is_coroutine", None) is _LEGACY_COROUTINE_MARKER
    )


def cameltosnake(camel_string: str) -> str:
    if not camel_string:
        return ""
    elif camel_string[0].isupper():
        return f"_{camel_string[0].lower()}{cameltosnake(camel_string[1:])}"
    else:
        return f"{camel_string[0]}{cameltosnake(camel_string[1:])}"


def camel_to_snake(s):
    if len(s) <= 1:
        return s.lower()

    return cameltosnake(s[0].lower() + s[1:])


def is_notebook():
    try:
        from IPython import get_ipython

        ip = get_ipython()
        if ip is None:
            return False
        return True
    except Exception:
        return False
