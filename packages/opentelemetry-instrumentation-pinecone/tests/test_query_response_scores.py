from unittest.mock import MagicMock

from opentelemetry.instrumentation.pinecone.query_handlers import set_query_response


def test_set_query_response_records_zero_score_metric():
    span = MagicMock()
    scores_metric = MagicMock()
    response = {
        "matches": [
            {"id": "a", "score": 0.0, "metadata": {}, "values": []},
            {"id": "b", "score": 0.5, "metadata": {}, "values": []},
        ]
    }

    set_query_response(span, scores_metric, {}, response)

    recorded = [c.args[0] for c in scores_metric.record.call_args_list]
    assert recorded == [0.0, 0.5]
