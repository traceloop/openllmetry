from collections import Counter

from opentelemetry.instrumentation.weaviate import WRAPPED_METHODS


def test_each_method_is_wrapped_once():
    # A target listed twice gets wrapped twice and emits two spans per call.
    targets = Counter(
        (method["module"], method["object"], method["method"])
        for method in WRAPPED_METHODS
    )
    duplicates = [target for target, count in targets.items() if count > 1]
    assert duplicates == []
