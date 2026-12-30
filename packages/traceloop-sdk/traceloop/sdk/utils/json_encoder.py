import dataclasses
import inspect
import json


class JSONEncoder(json.JSONEncoder):
    def default(self, o):
        if isinstance(o, dict):
            if "callbacks" in o:
                del o["callbacks"]
                return o
        if dataclasses.is_dataclass(o):
            return dataclasses.asdict(o)

        for name in ("to_json", "model_dump", "dict", "json"):
            method = getattr(o, name, None)
            if not callable(method) or inspect.iscoroutinefunction(method):
                continue
            result = method()
            if inspect.iscoroutine(result):
                # A synchronous wrapper can return a coroutine owned by the caller.
                continue
            if name == "json" and isinstance(result, str):
                # .json() returns a JSON string; parse to avoid double-encoding.
                try:
                    return json.loads(result)
                except (ValueError, TypeError):
                    return result
            return result

        if hasattr(o, "__class__"):
            return o.__class__.__name__

        return super().default(o)
