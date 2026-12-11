from abc import ABC
from datetime import datetime
from typing import Optional

from traceloop.sdk.client.http import HTTPClient


class BaseDatasetEntity(ABC):
    """
    Abstract base class for dataset-related objects with common attributes
    """

    created_at: datetime
    updated_at: datetime
    _http: HTTPClient

    def __init__(
        self,
        http: HTTPClient,
        created_at: Optional[datetime] = None,
        updated_at: Optional[datetime] = None,
    ):
        self._http = http
        self.created_at = created_at if created_at is not None else datetime.now()
        self.updated_at = updated_at if updated_at is not None else datetime.now()
