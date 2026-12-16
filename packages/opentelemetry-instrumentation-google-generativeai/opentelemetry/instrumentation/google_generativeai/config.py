from typing import Awaitable, Callable, Optional, Union


class Config:
    exception_logger = None
    use_legacy_attributes = True
    upload_base64_image: Optional[
        Callable[[str, str, str, str], Union[str, Awaitable[str]]]
    ] = None
