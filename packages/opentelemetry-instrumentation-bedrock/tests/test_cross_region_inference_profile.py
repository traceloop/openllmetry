"""Regression tests for Bedrock cross-region inference profile parsing.

The "global." prefix (AWS global cross-region inference profiles, e.g.
global.anthropic.claude-sonnet-4-20250514-v1:0) must be stripped like the
regional prefixes (us, us-gov, eu, apac). Otherwise _get_vendor_model returns
"global" as the model vendor, and span_utils silently drops prompt,
completion and finish-reason attributes for invoke_model spans.
"""

import pytest

from opentelemetry.instrumentation.bedrock import (
    _cross_region_check,
    _get_vendor_model,
)


@pytest.mark.parametrize("prefix", ["us", "us-gov", "eu", "apac", "global"])
def test_cross_region_check_strips_prefix(prefix):
    vendor, model = _cross_region_check(
        f"{prefix}.anthropic.claude-3-7-sonnet-20250219-v1:0"
    )
    assert (vendor, model) == ("anthropic", "claude-3-7-sonnet-20250219-v1:0")


def test_cross_region_check_plain_model_id():
    vendor, model = _cross_region_check("anthropic.claude-3-haiku-20240307-v1:0")
    assert (vendor, model) == ("anthropic", "claude-3-haiku-20240307-v1:0")


@pytest.mark.parametrize(
    "model_id, expected_model",
    [
        (
            "global.anthropic.claude-sonnet-4-20250514-v1:0",
            "claude-sonnet-4-20250514-v1:0",
        ),
        (
            "arn:aws:bedrock:us-east-1:012345678901:inference-profile/"
            "global.anthropic.claude-sonnet-4-20250514-v1:0",
            "claude-sonnet-4-20250514-v1",
        ),
    ],
)
def test_get_vendor_model_global_inference_profile(model_id, expected_model):
    provider, vendor, model = _get_vendor_model(model_id)
    assert provider == "aws.bedrock"
    assert vendor == "anthropic"
    assert model == expected_model
