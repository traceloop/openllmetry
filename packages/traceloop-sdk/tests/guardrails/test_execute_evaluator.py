from unittest.mock import AsyncMock, MagicMock

import pytest

from traceloop.sdk.guardrail.guardrail import Guardrails


@pytest.mark.asyncio
async def test_execute_evaluator_validates_with_config():
    client = AsyncMock()
    client.post.return_value.status_code = 200
    client.post.return_value.json = MagicMock(return_value={"result": {}, "pass": True})
    config = {"conditions": ["no tools called"], "threshold": 0.5}

    result = await Guardrails().execute_evaluator(
        "agent-flow-quality",
        {
            "trajectory_completions": '["Found 5 flights"]',
            "trajectory_prompts": '["Search for flights"]',
        },
        client,
        evaluator_config=config,
    )

    assert result.passed is True
    assert client.post.await_args.kwargs["json"]["config"] == config
