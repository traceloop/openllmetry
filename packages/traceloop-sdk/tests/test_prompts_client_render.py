import datetime

from traceloop.sdk.prompts.client import PromptRegistryClient
from traceloop.sdk.prompts.model import Message, ModelConfig, PromptVersion, TextContent


def _prompt_version(template):
    return PromptVersion(
        id="p1",
        hash="h1",
        version=1,
        created_at=datetime.datetime.now(),
        provider="openai",
        templating_engine="jinja2",
        messages=[Message(index=0, role="user", template=[TextContent(type="text", text=template)])],
        llm_config=ModelConfig(
            mode="chat",
            model="gpt",
            temperature=0.0,
            top_p=1.0,
            stop=[],
            frequency_penalty=0.0,
            presence_penalty=0.0,
        ),
    )


def test_render_messages_list_template_parses_each_content_text():
    prompt_version = _prompt_version("{{ name\n}}")
    assert PromptRegistryClient().render_messages(prompt_version, name="Alice") == [
        {"role": "user", "content": [{"type": "text", "text": "Alice"}]}
    ]
