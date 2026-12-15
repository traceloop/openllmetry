from threading import Event
from unittest.mock import MagicMock, patch

import requests
from traceloop.sdk.fetcher import thread_func


def test_polling_survives_connection_error():
    stop_polling_event = Event()
    prompt_registry = MagicMock()
    content_allow_list = MagicMock()
    content_allow_list.load.side_effect = lambda _: stop_polling_event.set()
    response = MagicMock(status_code=200)
    response.json.return_value = {"prompts": []}

    with patch(
        "traceloop.sdk.fetcher.requests.get",
        side_effect=[requests.exceptions.ConnectionError("reset"), response, response],
    ):
        thread_func(
            prompt_registry,
            content_allow_list,
            "https://api.traceloop.example",
            "api-key",
            stop_polling_event,
            seconds_interval=0,
        )

    prompt_registry.load.assert_called_once_with({"prompts": []})
    content_allow_list.load.assert_called_once_with({"prompts": []})
