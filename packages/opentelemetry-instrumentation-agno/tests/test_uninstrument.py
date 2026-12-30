"""Regression test: AgnoInstrumentor.uninstrument() must actually remove wrappers.

opentelemetry.instrumentation.utils.unwrap(obj, attr) splits a dotted obj
string into module path + class name and then does getattr(obj, attr) with
attr as a plain attribute name. The previous _uninstrument used the
wrap-style form unwrap("agno.agent", "Agent.run"), so attr "Agent.run"
never resolves on the agno.agent module and uninstrument() silently did
nothing.
"""
import wrapt
from opentelemetry.sdk.trace import TracerProvider

from opentelemetry.instrumentation.agno import AgnoInstrumentor


def _is_wrapped(fn):
    # wrapt 2.x function wrappers derive from BaseObjectProxy (ObjectProxy is
    # only a compatibility subclass of it); wrapt 1.x has no BaseObjectProxy.
    base = getattr(wrapt, "BaseObjectProxy", None) or wrapt.ObjectProxy
    return isinstance(fn, base) and hasattr(fn, "__wrapped__")


def _targets():
    from agno.agent import Agent

    targets = [(Agent, "run"), (Agent, "arun")]

    try:
        from agno.team import Team
    except ImportError:
        Team = None
    if Team is not None:
        targets += [(Team, "run"), (Team, "arun")]

    try:
        from agno.tools import FunctionCall
    except ImportError:
        FunctionCall = None
    if FunctionCall is not None:
        targets += [(FunctionCall, "execute"), (FunctionCall, "aexecute")]

    return targets


def test_uninstrument_removes_wrappers():
    instrumentor = AgnoInstrumentor()
    instrumentor.instrument(tracer_provider=TracerProvider())
    try:
        for cls, method in _targets():
            assert _is_wrapped(getattr(cls, method)), f"{cls.__name__}.{method} not wrapped"

        instrumentor.uninstrument()

        for cls, method in _targets():
            assert not _is_wrapped(getattr(cls, method)), (
                f"{cls.__name__}.{method} still wrapped after uninstrument()"
            )
    finally:
        # never leave wrappers behind for other tests
        instrumentor.uninstrument()
