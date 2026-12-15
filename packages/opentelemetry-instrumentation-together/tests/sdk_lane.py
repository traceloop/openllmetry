"""Helper for the SDK-lane check: fail fast when the wrong SDK version is installed."""


def check_lane(expected: str | None, installed: str) -> str | None:
    """Return an error message if `expected` is set and differs from `installed`, else None."""
    if not expected or expected == installed:
        return None
    return f"SDK lane mismatch: expected {expected}, installed {installed}"
