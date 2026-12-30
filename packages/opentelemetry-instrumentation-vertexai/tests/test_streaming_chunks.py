import pytest
from opentelemetry.instrumentation.vertexai import _awrap, _wrap
from opentelemetry.trace.status import StatusCode
from vertexai.generative_models import GenerationResponse
from vertexai.language_models import TextGenerationResponse

TO_WRAP = {"span_name": "vertexai.generate_content"}
FUNCTION_CALL = {"function_call": {"name": "get_weather", "args": {"city": "Paris"}}}


def _response(*parts):
    return GenerationResponse.from_dict(
        {
            "candidates": [{"content": {"role": "model", "parts": list(parts)}}],
            "usage_metadata": {
                "prompt_token_count": 3,
                "candidates_token_count": 4,
                "total_token_count": 7,
            },
        }
    )


CHUNKS = {
    "function_call": ([_response(FUNCTION_CALL)], ""),
    "text_then_function_call": (
        [_response({"text": "Checking. "}), _response(FUNCTION_CALL)],
        "Checking. ",
    ),
    "text_and_function_call_in_one_chunk": (
        [_response({"text": "Checking."}, FUNCTION_CALL)],
        "Checking.",
    ),
    "blocked_by_safety_filters": ([GenerationResponse.from_dict({"candidates": []})], ""),
    "text_generation_model": (
        [
            TextGenerationResponse(text="Hello ", _prediction_response=None),
            TextGenerationResponse(text="world", _prediction_response=None),
        ],
        "Hello world",
    ),
}


@pytest.fixture(params=CHUNKS.values(), ids=CHUNKS.keys())
def stream(request):
    return request.param


def _assert_finished_span(span_exporter, chunks):
    (span,) = span_exporter.get_finished_spans()
    assert span.status.status_code == StatusCode.UNSET
    if isinstance(chunks[0], GenerationResponse) and chunks[0].candidates:
        assert span.attributes["gen_ai.usage.input_tokens"] == 3
        assert span.attributes["gen_ai.usage.output_tokens"] == 4
    return span


def test_sync_stream_yields_every_chunk_and_ends_span(
    tracer_provider, span_exporter, stream
):
    chunks, expected_text = stream

    def generate(*args, **kwargs):
        yield from chunks

    wrapper = _wrap(tracer_provider.get_tracer(__name__), None, TO_WRAP)
    received = list(wrapper(generate, object(), (), {}))

    assert [id(chunk) for chunk in received] == [id(chunk) for chunk in chunks]
    span = _assert_finished_span(span_exporter, chunks)
    assert span.attributes.get("gen_ai.completion.0.content", "") == expected_text


async def test_async_stream_yields_every_chunk_and_ends_span(
    tracer_provider, span_exporter, stream
):
    chunks, _ = stream

    async def generate(*args, **kwargs):
        async def iterate():
            for chunk in chunks:
                yield chunk

        return iterate()

    wrapper = _awrap(tracer_provider.get_tracer(__name__), None, TO_WRAP)
    received = [chunk async for chunk in await wrapper(generate, object(), (), {})]

    assert [id(chunk) for chunk in received] == [id(chunk) for chunk in chunks]
    _assert_finished_span(span_exporter, chunks)


def test_provider_error_while_streaming_reaches_the_application(tracer_provider):
    def generate(*args, **kwargs):
        yield _response(FUNCTION_CALL)
        raise ValueError("provider failed")

    wrapper = _wrap(tracer_provider.get_tracer(__name__), None, TO_WRAP)
    with pytest.raises(ValueError, match="provider failed"):
        list(wrapper(generate, object(), (), {}))
