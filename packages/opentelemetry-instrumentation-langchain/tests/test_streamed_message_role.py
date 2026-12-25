import json

import pytest
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, AIMessageChunk, HumanMessage
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult
from opentelemetry.instrumentation.langchain.utils import TRACELOOP_TRACE_CONTENT
from opentelemetry.semconv._incubating.attributes import gen_ai_attributes


class StreamingChatModel(BaseChatModel):
    @property
    def _llm_type(self) -> str:
        return "streaming-chat-model"

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content="Hello there"))])

    def _stream(self, messages, stop=None, run_manager=None, **kwargs):
        for text in ("Hello ", "there"):
            yield ChatGenerationChunk(message=AIMessageChunk(content=text))


@pytest.mark.asyncio
@pytest.mark.parametrize("entrypoint", ["invoke", "ainvoke", "stream", "astream"])
async def test_chat_output_span_preserves_assistant_role(instrument_legacy, span_exporter, monkeypatch, entrypoint):
    monkeypatch.setenv(TRACELOOP_TRACE_CONTENT, "True")
    model = StreamingChatModel()
    messages = [HumanMessage(content="Say hello")]
    if entrypoint == "invoke":
        output = [model.invoke(messages)]
    elif entrypoint == "ainvoke":
        output = [await model.ainvoke(messages)]
    elif entrypoint == "stream":
        output = list(model.stream(messages))
    else:
        output = [chunk async for chunk in model.astream(messages)]

    assert "".join(message.content for message in output) == "Hello there"
    [span] = span_exporter.get_finished_spans()
    [message] = json.loads(span.attributes[gen_ai_attributes.GEN_AI_OUTPUT_MESSAGES])
    assert message["role"] == "assistant"
    assert message["parts"] == [{"type": "text", "content": "Hello there"}]
