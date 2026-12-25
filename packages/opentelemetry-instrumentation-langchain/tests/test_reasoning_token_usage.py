import pytest
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, AIMessageChunk, HumanMessage
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult
from opentelemetry.semconv._incubating.attributes import gen_ai_attributes
from opentelemetry.semconv_ai import SpanAttributes


class ReasoningChatModel(BaseChatModel):
    reasoning_counts: list[int | None]

    @property
    def _llm_type(self) -> str:
        return "reasoning-chat-model"

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        generations = []
        for reasoning in self.reasoning_counts:
            usage = {"input_tokens": 3, "output_tokens": 10, "total_tokens": 13}
            if reasoning is not None:
                usage["output_token_details"] = {"reasoning": reasoning}
            message = AIMessage(content="A result", usage_metadata=usage)
            generations.append(ChatGeneration(message=message))
        return ChatResult(generations=generations)

    def _stream(self, messages, stop=None, run_manager=None, **kwargs):
        yield ChatGenerationChunk(message=AIMessageChunk(content="A result"))
        yield ChatGenerationChunk(
            message=AIMessageChunk(
                content="",
                usage_metadata={
                    "input_tokens": 3,
                    "output_tokens": 10,
                    "total_tokens": 13,
                    "output_token_details": {"reasoning": self.reasoning_counts[0]},
                },
            )
        )


@pytest.mark.asyncio
@pytest.mark.parametrize("use_async", [False, True], ids=["invoke", "ainvoke"])
@pytest.mark.parametrize(
    ("reasoning_counts", "expected"),
    [([4, 7], 11), ([0, None], 0), ([None, None], None)],
)
async def test_chat_span_records_reasoning_token_usage(
    instrument_legacy, span_exporter, reasoning_counts, expected, use_async
):
    model = ReasoningChatModel(reasoning_counts=reasoning_counts)
    messages = [HumanMessage(content="Plan a recipe")]
    if use_async:
        await model.ainvoke(messages)
    else:
        model.invoke(messages)

    [span] = span_exporter.get_finished_spans()
    assert span.attributes[gen_ai_attributes.GEN_AI_USAGE_OUTPUT_TOKENS] == 20
    assert span.attributes.get(SpanAttributes.GEN_AI_USAGE_REASONING_TOKENS) == expected


@pytest.mark.asyncio
@pytest.mark.parametrize("use_async", [False, True], ids=["stream", "astream"])
async def test_streamed_chat_span_records_final_reasoning_token_usage(instrument_legacy, span_exporter, use_async):
    model = ReasoningChatModel(reasoning_counts=[4])
    messages = [HumanMessage(content="Plan a recipe")]
    chunks = [chunk async for chunk in model.astream(messages)] if use_async else list(model.stream(messages))

    assert "".join(chunk.content for chunk in chunks) == "A result"
    [span] = span_exporter.get_finished_spans()
    assert span.attributes[gen_ai_attributes.GEN_AI_USAGE_OUTPUT_TOKENS] == 10
    assert span.attributes.get(SpanAttributes.GEN_AI_USAGE_REASONING_TOKENS) == 4
