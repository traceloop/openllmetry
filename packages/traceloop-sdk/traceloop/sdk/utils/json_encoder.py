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

        for name in ("to_json", "model_dump"):
            method = getattr(o, name, None)
            if callable(method) and not inspect.iscoroutinefunction(method):
                result = method()
                # A synchronous wrapper can return a coroutine owned by the caller.
                if not inspect.iscoroutine(result):
                    return result

        if hasattr(o, "dict"):
            dict_method = o.dict
            if callable(dict_method) and not inspect.iscoroutinefunction(dict_method):
                result = dict_method()
                if not inspect.iscoroutine(result):
                    return result
                result.close()

        if hasattr(o, "json"):
            json_method = o.json
            if callable(json_method) and not inspect.iscoroutinefunction(json_method):
                result = json_method()
                if inspect.iscoroutine(result):
                    result.close()
                elif isinstance(result, str):
                    # .json() returns a JSON string; parse to avoid double-encoding.
                    try:
                        return json.loads(result)
                    except (ValueError, TypeError):
                        return result
                else:
                    return result

        if hasattr(o, "__class__"):
            return o.__class__.__name__

        return super().default(o)
