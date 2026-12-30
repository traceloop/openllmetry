import os
from tempfile import TemporaryDirectory

# One database for the whole test run. Not a fixed path: tox SDK lanes run these tests at the
# same time in the same directory.
_db_dir = TemporaryDirectory(ignore_cleanup_errors=True)
MILVUS_DB = os.path.join(_db_dir.name, "milvus.db")


def find_metrics_by_name(metrics_data, target_name):
    """Return a list of metrics with the given name from the reader."""
    matching_metrics = []
    for rm in metrics_data.resource_metrics:
        for sm in rm.scope_metrics:
            for metric in sm.metrics:
                if metric.name == target_name:
                    matching_metrics.append(metric)
    return matching_metrics
