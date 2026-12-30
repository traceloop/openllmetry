"""Regression test: LangChainInstrumentor.uninstrument() must remove wrappers.

opentelemetry.instrumentation.utils.unwrap(obj, attr) splits a dotted obj
string into module path + class name and then does getattr(obj, attr) with
attr as a plain attribute name. The previous _uninstrument used wrap-style
calls such as unwrap("langgraph.pregel", "Pregel.stream"), so attr
"Pregel.stream" never resolves and uninstrument() silently did nothing
for every class-method target.
"""
import pytest
import wrapt
from opentelemetry.sdk.trace import TracerProvider

from opentelemetry.instrumentation.langchain import LangchainInstrumentor
from opentelemetry.instrumentation.langchain.config import Config


@pytest.fixture
def restore_session_instrumentation(instrument_legacy, tracer_provider, meter_provider):
    """Restore the session-scoped LangChain instrumentation after the test.

    instrument_legacy is session-scoped and LangchainInstrumentor is a
    singleton wrapping classes process-wide, so the uninstrument() call
    in this test would otherwise leave every later test in this process
    without LangChain spans. Snapshot Config first (constructing a bare
    instrumentor resets it), then on teardown uninstrument and
    re-instrument with the session providers. instrument_legacy yields
    nothing, so the singleton is fetched directly here.
    """
    config_snapshot = {
        name: getattr(Config, name)
        for name in (
            "exception_logger",
            "use_legacy_attributes",
            "event_logger",
            "metadata_key_prefix",
        )
    }
    instrumentor = LangchainInstrumentor()
    yield instrumentor
    instrumentor.uninstrument()
    for name, value in config_snapshot.items():
        setattr(Config, name, value)
    instrumentor.instrument(
        tracer_provider=tracer_provider,
        meter_provider=meter_provider,
    )


def _is_wrapped(fn):
    # wrapt 2.x function wrappers derive from BaseObjectProxy (ObjectProxy is
    # only a compatibility subclass of it); wrapt 1.x has no BaseObjectProxy.
    base = getattr(wrapt, "BaseObjectProxy", None) or wrapt.ObjectProxy
    return isinstance(fn, base) and hasattr(fn, "__wrapped__")


def _targets():
    targets = []

    from langchain_core.callbacks import BaseCallbackManager

    targets.append((BaseCallbackManager, "__init__"))

    try:
        from langgraph.pregel import Pregel
    except ImportError:
        Pregel = None
    if Pregel is not None:
        targets += [(Pregel, "stream"), (Pregel, "astream")]

    try:
        from langgraph.types import Command
    except ImportError:
        Command = None
    if Command is not None:
        targets.append((Command, "__init__"))

    try:
        from langchain.agents.middleware.types import AgentMiddleware
    except ImportError:
        AgentMiddleware = None
    if AgentMiddleware is not None:
        for hook in (
            "before_model",
            "after_model",
            "before_agent",
            "after_agent",
            "abefore_model",
            "aafter_model",
            "abefore_agent",
            "aafter_agent",
        ):
            if hasattr(AgentMiddleware, hook):
                targets.append((AgentMiddleware, hook))

    # Module-level factory functions, patched at both definition and
    # re-export locations.
    try:
        import importlib as _il

        _lg_executor = _il.import_module("langgraph.prebuilt.chat_agent_executor")
        _lg_create = _il.import_module("langgraph.prebuilt")
        if hasattr(_lg_executor, "create_react_agent"):
            targets.append((_lg_executor, "create_react_agent"))
        if hasattr(_lg_create, "create_react_agent"):
            targets.append((_lg_create, "create_react_agent"))
    except ImportError:
        pass

    try:
        import importlib as _il

        _lc_factory = _il.import_module("langchain.agents.factory")
        _lc_create = _il.import_module("langchain.agents")
        if hasattr(_lc_factory, "create_agent"):
            targets.append((_lc_factory, "create_agent"))
        if hasattr(_lc_create, "create_agent"):
            targets.append((_lc_create, "create_agent"))
    except ImportError:
        pass

    # Optional OpenAI LLM classes (wrapped only when those packages exist).
    for module_path, class_name in (
        ("langchain_community.llms.openai", "BaseOpenAI"),
        ("langchain_openai.llms.base", "BaseOpenAI"),
        ("langchain_openai.chat_models.base", "BaseChatOpenAI"),
    ):
        try:
            import importlib

            cls = getattr(importlib.import_module(module_path), class_name)
        except (ImportError, AttributeError):
            continue
        # BaseOpenAI streaming methods are wrapped/unwrapped too;
        # BaseChatOpenAI streaming is intentionally left unwrapped.
        methods = ("_generate", "_agenerate")
        if class_name == "BaseOpenAI":
            methods += ("_stream", "_astream")
        for method in methods:
            if hasattr(cls, method):
                targets.append((cls, method))

    return targets


def test_uninstrument_removes_wrappers(restore_session_instrumentation):
    instrumentor = LangchainInstrumentor()
    instrumentor.instrument(tracer_provider=TracerProvider())
    try:
        for obj, method in _targets():
            assert _is_wrapped(getattr(obj, method)), f"{obj}.{method} not wrapped"

        instrumentor.uninstrument()

        for obj, method in _targets():
            assert not _is_wrapped(getattr(obj, method)), (
                f"{obj}.{method} still wrapped after uninstrument()"
            )
    finally:
        # never leave wrappers behind for other tests
        instrumentor.uninstrument()
