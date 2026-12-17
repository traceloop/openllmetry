from opentelemetry.instrumentation.langchain.callback_handler import (
    _extract_namespace_from_serialized,
)
from opentelemetry.instrumentation.langchain.vendor_detection import (
    detect_vendor_from_class,
)


def test_subclass_uses_namespace():
    assert (
        detect_vendor_from_class("ChatLLM", ["langchain", "chat_models", "openai"])
        == "openai"
    )


def test_class_name_still_wins():
    assert (
        detect_vendor_from_class(
            "AzureChatOpenAI", ["langchain", "chat_models", "azure_openai"]
        )
        == "azure.ai.openai"
    )


def test_azure_subclass_via_namespace():
    assert (
        detect_vendor_from_class(
            "CompanyChat", ["langchain", "chat_models", "azure_openai"]
        )
        == "azure.ai.openai"
    )


def test_partner_package_namespace():
    assert (
        detect_vendor_from_class("CustomChat", ["langchain_aws", "chat_models"])
        == "aws.bedrock"
    )


def test_unknown_falls_back():
    assert detect_vendor_from_class("MyModel", ["my_app", "models"]) == "langchain"
    assert detect_vendor_from_class("") == "langchain"


def test_namespace_only_for_serializable():
    assert _extract_namespace_from_serialized(
        {"type": "constructor", "id": ["langchain", "chat_models", "openai", "ChatLLM"]}
    ) == ["langchain", "chat_models", "openai"]
    # not_implemented ids hold the user's own module path, which must not match
    assert (
        _extract_namespace_from_serialized(
            {"type": "not_implemented", "id": ["my_openai_utils", "Model"]}
        )
        == []
    )
    assert _extract_namespace_from_serialized(None) == []
    assert _extract_namespace_from_serialized({}) == []
    assert (
        _extract_namespace_from_serialized({"type": "constructor", "id": "ChatLLM"})
        == []
    )
