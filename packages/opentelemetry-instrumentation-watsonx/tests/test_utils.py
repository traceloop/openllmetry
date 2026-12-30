from opentelemetry.instrumentation.watsonx.config import Config
from opentelemetry.instrumentation.watsonx.utils import dont_throw


def test_dont_throw_swallows_the_instrumented_error():
    @dont_throw
    def failing():
        raise ValueError("boom")

    assert failing() is None


def test_dont_throw_survives_a_raising_exception_logger(monkeypatch):
    """A callback that raises must not escape and replace the caller's own error."""

    def raising_logger(error):
        raise RuntimeError("exception_logger blew up")

    monkeypatch.setattr(Config, "exception_logger", raising_logger)

    @dont_throw
    def failing():
        raise ValueError("boom")

    assert failing() is None


def test_dont_throw_still_calls_the_exception_logger(monkeypatch):
    seen = []

    def logger(error):
        seen.append(error)

    monkeypatch.setattr(Config, "exception_logger", logger)

    @dont_throw
    def failing():
        raise ValueError("boom")

    assert failing() is None
    assert len(seen) == 1
    assert str(seen[0]) == "boom"
