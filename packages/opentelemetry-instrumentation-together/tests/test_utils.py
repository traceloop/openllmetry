import asyncio
from types import SimpleNamespace

import pytest
from opentelemetry.instrumentation.together.config import Config
from opentelemetry.instrumentation.together.utils import dont_throw, error_type, server_attributes
from opentelemetry.semconv.attributes.server_attributes import SERVER_ADDRESS, SERVER_PORT
from together import AsyncTogether, Together


def test_dont_throw_swallows_errors_from_async_functions(monkeypatch):
    errors = []
    monkeypatch.setattr(Config, "exception_logger", errors.append)

    @dont_throw
    async def fails():
        raise ValueError("telemetry failure")

    assert asyncio.run(fails()) is None
    assert [str(error) for error in errors] == ["telemetry failure"]


def test_dont_throw_returns_the_result_of_async_functions():
    @dont_throw
    async def succeeds():
        return "parsed"

    assert asyncio.run(succeeds()) == "parsed"


def test_dont_throw_survives_a_raising_exception_logger(monkeypatch):
    def raising_logger(error):
        raise RuntimeError("exception_logger failed")

    monkeypatch.setattr(Config, "exception_logger", raising_logger)

    @dont_throw
    def fails():
        raise ValueError("telemetry failure")

    @dont_throw
    async def afails():
        raise ValueError("telemetry failure")

    assert fails() is None
    assert asyncio.run(afails()) is None


class RateLimitError(Exception):
    pass


def test_error_type_is_the_fully_qualified_class_name():
    assert error_type(RateLimitError()) == f"{__name__}.RateLimitError"


def test_error_type_keeps_builtin_names_bare():
    assert error_type(TimeoutError()) == "TimeoutError"


def _resource(base_url):
    return SimpleNamespace(_client=SimpleNamespace(base_url=base_url))


@pytest.mark.parametrize(
    "base_url, expected",
    [
        ("https://api.together.xyz/v1/", {SERVER_ADDRESS: "api.together.xyz", SERVER_PORT: 443}),
        ("http://localhost:8000/v1", {SERVER_ADDRESS: "localhost", SERVER_PORT: 8000}),
        ("http://my-endpoint.internal/v1", {SERVER_ADDRESS: "my-endpoint.internal", SERVER_PORT: 80}),
    ],
)
def test_server_attributes_come_from_the_client_base_url(base_url, expected):
    assert server_attributes(_resource(base_url)) == expected


@pytest.mark.parametrize("instance", [None, SimpleNamespace(), _resource(None), _resource("not a url")])
def test_server_attributes_are_empty_without_a_base_url(instance):
    assert server_attributes(instance) == {}


@pytest.mark.parametrize("client_cls", [Together, AsyncTogether])
def test_server_attributes_follow_a_custom_client_base_url(client_cls):
    """Reads the real client of the installed together version: `base_url` is a str
    on 1.x and an httpx.URL on 2.x/3.x."""
    client = client_cls(api_key="test", base_url="http://localhost:8000/v1")

    expected = {SERVER_ADDRESS: "localhost", SERVER_PORT: 8000}
    assert server_attributes(client.chat.completions) == expected
    assert server_attributes(client.completions) == expected
