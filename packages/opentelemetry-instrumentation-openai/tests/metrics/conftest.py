import pytest

from ..vcr_filters import FILTERED_REQUEST_HEADERS, scrub_response_headers


@pytest.fixture(scope="module")
def vcr_config():
    return {
        "filter_headers": FILTERED_REQUEST_HEADERS,
        "before_record_response": scrub_response_headers,
        "decode_compressed_response": True,
        "ignore_hosts": ["openaipublic.blob.core.windows.net"],
    }
