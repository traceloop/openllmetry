import json
import warnings

import pytest
from openai import OpenAI
from opentelemetry.semconv._incubating.attributes import (
    gen_ai_attributes as GenAIAttributes,
)
from pydantic.warnings import PydanticDeprecatedSince20
from traceloop.sdk.prompts import get_prompt
from traceloop.sdk.prompts.client import PromptRegistryClient
from traceloop.sdk.prompts.model import PromptVersion

prompts_json = """
{
  "prompts": [
    {
      "id": "clpuabf3h0002kdmoz3k3hesu",
      "created_at": "2023-12-06T21:31:58.637Z",
      "updated_at": "2023-12-06T21:31:58.637Z",
      "org_id": "82930720-5041-4deb-b1a5-705cc46bda3c",
      "key": "joke_generator",
      "versions": [
        {
          "id": "clpuabf780000106giwxkinpq",
          "prompt_id": "clpuabf3h0002kdmoz3k3hesu",
          "created_at": "2023-12-06T21:31:58.772Z",
          "updated_at": "2024-01-07T08:25:17.194Z",
          "author": "tomer f",
          "org_id": "82930720-5041-4deb-b1a5-705cc46bda3c",
          "hash": "8296b2fe",
          "version": 0,
          "name": "dfgdfg",
          "provider": "openai",
          "templating_engine": "jinja2",
          "messages": [
            {
              "role": "user",
              "index": 0,
              "template": "Tell me a joke about OpenTelemetry, {{style}} style",
              "variables": [
                "style"
              ]
            }
          ],
          "llm_config": {
            "mode": "chat",
            "stop": [],
            "model": "gpt-3.5-turbo",
            "top_p": 1,
            "temperature": 1,
            "presence_penalty": 0,
            "frequency_penalty": 0
          },
          "publishable": true
        }
      ],
      "target": {
        "id": "clr38ainb0001mrby3q81lec6",
        "updated_at": "2024-01-07T08:24:55.271Z",
        "prompt_id": "clpuabf3h0002kdmoz3k3hesu",
        "org_id": "82930720-5041-4deb-b1a5-705cc46bda3c",
        "environment": "dev",
        "version": "clpuabf780000106giwxkinpq"
      }
    }
  ],
  "environment": "dev"
}
"""

prompts_with_tools_json = """
{
  "prompts": [
    {
      "id": "clpuabf3h0002kdmoz3k3hesu",
      "created_at": "2023-12-06T21:31:58.637Z",
      "updated_at": "2023-12-06T21:31:58.637Z",
      "org_id": "82930720-5041-4deb-b1a5-705cc46bda3c",
      "key": "joke_generator",
      "versions": [
        {
          "id": "clpuabf780000106giwxkinpq",
          "prompt_id": "clpuabf3h0002kdmoz3k3hesu",
          "created_at": "2023-12-06T21:31:58.772Z",
          "updated_at": "2024-01-07T08:25:17.194Z",
          "author": "tomer f",
          "org_id": "82930720-5041-4deb-b1a5-705cc46bda3c",
          "hash": "8296b2fe",
          "version": 0,
          "name": "dfgdfg",
          "provider": "openai",
          "templating_engine": "jinja2",
          "messages": [
            {
              "role": "user",
              "index": 0,
              "template": "Tell me a joke about OpenTelemetry, {{style}} style",
              "variables": [
                "style"
              ]
            }
          ],
          "llm_config": {
            "mode": "chat",
            "stop": [],
            "model": "gpt-3.5-turbo",
            "top_p": 1,
            "temperature": 1,
            "presence_penalty": 0,
            "frequency_penalty": 0,
            "tool_choice": "required",
            "tools": [
              {
                "type": "function",
                "function": {
                  "name": "get_joke",
                  "description": "Get a joke about OpenTelemetry",
                  "parameters": {
                    "type": "object",
                    "properties": {
                      "style": {
                        "type": "string",
                        "description": "The style of the joke"
                      }
                    },
                    "required": ["style"]
                  }
                }
              }
            ]
          },
          "publishable": true
        }
      ],
      "target": {
        "id": "clr38ainb0001mrby3q81lec6",
        "updated_at": "2024-01-07T08:24:55.271Z",
        "prompt_id": "clpuabf3h0002kdmoz3k3hesu",
        "org_id": "82930720-5041-4deb-b1a5-705cc46bda3c",
        "environment": "dev",
        "version": "clpuabf780000106giwxkinpq"
      }
    }
  ],
  "environment": "dev"
}
"""

prompts_with_response_format_json = """

{
  "prompts": [
    {
      "id": "clpuabf3h0002kdmoz3k3hesu",
      "created_at": "2023-12-06T21:31:58.637Z",
      "updated_at": "2023-12-06T21:31:58.637Z",
      "org_id": "82930720-5041-4deb-b1a5-705cc46bda3c",
      "key": "joke_generator",
      "versions": [
        {
          "id": "clpuabf780000106giwxkinpq",
          "prompt_id": "clpuabf3h0002kdmoz3k3hesu",
          "created_at": "2023-12-06T21:31:58.772Z",
          "updated_at": "2024-01-07T08:25:17.194Z",
          "author": "tomer f",
          "org_id": "82930720-5041-4deb-b1a5-705cc46bda3c",
          "hash": "8296b2fe",
          "version": 0,
          "name": "dfgdfg",
          "provider": "openai",
          "templating_engine": "jinja2",
          "messages": [
            {
              "role": "user",
              "index": 0,
              "template": "Tell me a joke about OpenTelemetry, {{style}} style",
              "variables": [
                "style"
              ]
            }
          ],
          "llm_config": {
            "mode": "chat",
            "stop": [],
            "model": "gpt-4o-mini",
            "top_p": 1,
            "presence_penalty": 0,
            "frequency_penalty": 0,
            "temperature": 1,
            "response_format": {
              "type": "json_schema",
              "json_schema": {
                "name": "joke",
                "schema": {
                  "type": "object",
                  "properties": {
                    "joke": {
                      "type": "string",
                      "description": "The joke"
                    }
                  }
                }
              }
            }
          },
          "publishable": true
        }
      ],
      "target": {
        "id": "clr38ainb0001mrby3q81lec6",
        "updated_at": "2024-01-07T08:24:55.271Z",
        "prompt_id": "clpuabf3h0002kdmoz3k3hesu",
        "org_id": "82930720-5041-4deb-b1a5-705cc46bda3c",
        "environment": "dev",
        "version": "clpuabf780000106giwxkinpq"
      }
    }
  ]
}
"""


@pytest.fixture
def openai_client():
    return OpenAI()


@pytest.mark.vcr
def test_prompt_management(exporter, openai_client):
    PromptRegistryClient()._registry.load(prompts_json=json.loads(prompts_json))
    prompt_args = get_prompt(key="joke_generator", variables={"style": "pirate"})
    openai_client.chat.completions.create(**prompt_args)

    spans = exporter.get_finished_spans()
    assert [span.name for span in spans] == [
        "openai.chat",
    ]
    open_ai_span = spans[0]
    assert "Tell me a joke about OpenTelemetry, pirate style" in (
        open_ai_span.attributes[GenAIAttributes.GEN_AI_INPUT_MESSAGES]
    )
    assert open_ai_span.attributes.get(GenAIAttributes.GEN_AI_OUTPUT_MESSAGES)
    assert open_ai_span.attributes.get("traceloop.prompt.key") == "joke_generator"


@pytest.mark.vcr
def test_prompt_management_with_tools(exporter, openai_client):
    PromptRegistryClient()._registry.load(
        prompts_json=json.loads(prompts_with_tools_json)
    )
    prompt_args = get_prompt(key="joke_generator", variables={"style": "pirate"})
    openai_client.chat.completions.create(**prompt_args)

    spans = exporter.get_finished_spans()
    open_ai_span = spans[0]
    output = open_ai_span.attributes.get(GenAIAttributes.GEN_AI_OUTPUT_MESSAGES)
    assert output is not None
    parsed = json.loads(output)
    tool_call_parts = [p for m in parsed for p in m.get("parts", []) if p.get("type") == "tool_call"]
    assert any(p.get("name") == "get_joke" for p in tool_call_parts)


@pytest.mark.vcr
def test_prompt_management_with_response_format(exporter, openai_client):
    PromptRegistryClient()._registry.load(
        prompts_json=json.loads(prompts_with_response_format_json)
    )
    prompt_args = get_prompt(key="joke_generator", variables={"style": "pirate"})
    openai_client.chat.completions.create(**prompt_args)

    spans = exporter.get_finished_spans()
    open_ai_span = spans[0]
    output = open_ai_span.attributes.get(GenAIAttributes.GEN_AI_OUTPUT_MESSAGES)
    assert output is not None
    parsed = json.loads(output)
    content = parsed[0]["parts"][0]["content"]
    try:
        json.loads(content)
    except json.JSONDecodeError:
        pytest.fail("Response content is not valid JSON")


def test_render_messages_with_image_content_emits_no_pydantic_deprecation():
    prompt_version = PromptVersion(
        id="version-id",
        hash="abc123",
        version=0,
        created_at="2024-01-07T08:25:17.194Z",
        provider="openai",
        templating_engine="jinja2",
        messages=[
            {
                "index": 0,
                "role": "user",
                "template": [
                    {
                        "type": "image_url",
                        "image_url": {"url": "https://example.com/cat.png"},
                    }
                ],
            }
        ],
        llm_config={
            "mode": "chat",
            "model": "gpt-4o",
            "temperature": 0.5,
            "top_p": 1,
            "stop": [],
            "frequency_penalty": 0,
            "presence_penalty": 0,
        },
    )

    with warnings.catch_warnings():
        warnings.simplefilter("error", PydanticDeprecatedSince20)
        rendered = PromptRegistryClient().render_messages(prompt_version)

    assert rendered == [
        {
            "role": "user",
            "content": [
                {
                    "type": "image_url",
                    "image_url": {"url": "https://example.com/cat.png"},
                }
            ],
        }
    ]


def test_render_messages_with_multimodal_text_and_image_content():
    prompt_version = PromptVersion(
        id="version-id",
        hash="abc123",
        version=0,
        created_at="2024-01-07T08:25:17.194Z",
        provider="openai",
        templating_engine="jinja2",
        messages=[
            {
                "index": 0,
                "role": "user",
                "template": [
                    {
                        "type": "text",
                        "text": "Describe this {{\n  subject\n}} in {{style}} style.",
                    },
                    {
                        "type": "image_url",
                        "image_url": {"url": "https://example.com/{{literal_braces}}.png"},
                    },
                    {
                        "type": "text",
                        "text": "Keep it brief.",
                    },
                ],
            }
        ],
        llm_config={
            "mode": "chat",
            "model": "gpt-4o",
            "temperature": 0.5,
            "top_p": 1,
            "stop": [],
            "frequency_penalty": 0,
            "presence_penalty": 0,
        },
    )

    rendered = PromptRegistryClient().render_messages(
        prompt_version, subject="cat", style="haiku"
    )

    assert rendered == [
        {
            "role": "user",
            "content": [
                {
                    "type": "text",
                    "text": "Describe this cat in haiku style.",
                },
                {
                    "type": "image_url",
                    "image_url": {"url": "https://example.com/{{literal_braces}}.png"},
                },
                {
                    "type": "text",
                    "text": "Keep it brief.",
                },
            ],
        }
    ]


def test_render_messages_with_multimodal_text_missing_variable():
    prompt_version = PromptVersion(
        id="version-id",
        hash="abc123",
        version=0,
        created_at="2024-01-07T08:25:17.194Z",
        provider="openai",
        templating_engine="jinja2",
        messages=[
            {
                "index": 0,
                "role": "user",
                "template": [
                    {
                        "type": "text",
                        "text": "Describe this {{subject}} in {{style}} style.",
                    },
                    {
                        "type": "image_url",
                        "image_url": {"url": "https://example.com/cat.png"},
                    },
                ],
            }
        ],
        llm_config={
            "mode": "chat",
            "model": "gpt-4o",
            "temperature": 0.5,
            "top_p": 1,
            "stop": [],
            "frequency_penalty": 0,
            "presence_penalty": 0,
        },
    )

    with pytest.raises(Exception, match="Input variables: style are missing"):
        PromptRegistryClient().render_messages(prompt_version, subject="cat")
        
