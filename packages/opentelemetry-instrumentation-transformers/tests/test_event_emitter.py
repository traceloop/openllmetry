import subprocess
import sys
import textwrap

# opentelemetry-sdk 1.46.0 removed the private `opentelemetry.sdk._logs._internal`
# package. Simulate that removal in a fresh interpreter, so the locked SDK version
# does not hide the problem, then import the event emitter and emit events.
_SCRIPT = textwrap.dedent(
    """
    import importlib.abc
    import os
    import sys

    BLOCKED = "opentelemetry.sdk._logs._internal"


    class _BlockRemovedSdkModule(importlib.abc.MetaPathFinder):
        def find_spec(self, fullname, path=None, target=None):
            if fullname == BLOCKED or fullname.startswith(BLOCKED + "."):
                raise ModuleNotFoundError(f"No module named '{fullname}'", name=fullname)
            return None


    sys.meta_path.insert(0, _BlockRemovedSdkModule())

    os.environ["TRACELOOP_TRACE_CONTENT"] = "true"

    from opentelemetry._logs import LogRecord
    from opentelemetry.instrumentation.transformers.config import Config
    from opentelemetry.instrumentation.transformers.event_emitter import (
        emit_prompt_events,
        emit_response_events,
    )

    Config.use_legacy_attributes = False


    class _RecordingLogger:
        def __init__(self):
            self.records = []

        def emit(self, record):
            self.records.append(record)


    event_logger = _RecordingLogger()
    emit_prompt_events(("Tell me a joke",), {}, event_logger)
    emit_response_events([{"generated_text": "A joke"}], event_logger)

    assert [type(r) for r in event_logger.records] == [LogRecord, LogRecord], event_logger.records
    prompt, choice = event_logger.records
    assert prompt.event_name == "gen_ai.user.message"
    assert prompt.body == {"content": "Tell me a joke"}
    assert prompt.attributes == {"gen_ai.system": "transformers"}
    assert choice.event_name == "gen_ai.choice"
    assert choice.body == {
        "index": 0,
        "message": {"content": "A joke"},
        "finish_reason": "unknown",
    }
    assert choice.attributes == {"gen_ai.system": "transformers"}
    """
)


def test_event_emitter_works_without_private_sdk_logs_module():
    result = subprocess.run(
        [sys.executable, "-c", _SCRIPT],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stderr
