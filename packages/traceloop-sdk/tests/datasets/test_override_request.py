from traceloop.sdk.datasets.model import OverrideDatasetRequest


def test_prepare_override_request_keeps_only_requested_fields(datasets):
    request = OverrideDatasetRequest(rows=[{"a": "x"}])

    clean = datasets._prepare_override_request(request)

    assert clean.model_dump(exclude_unset=True) == {"rows": [{"a": "x"}]}
