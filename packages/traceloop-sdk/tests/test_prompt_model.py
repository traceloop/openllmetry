import subprocess
import sys


def test_prompt_model_import_emits_no_pydantic_deprecation_warning():
    # Import in a fresh interpreter so the prompt model classes shared with
    # the rest of the test session are not replaced (as importlib.reload would).
    code = (
        "import warnings\n"
        "from pydantic.warnings import PydanticDeprecatedSince20\n"
        "warnings.simplefilter('error', PydanticDeprecatedSince20)\n"
        "import traceloop.sdk.prompts.model\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, timeout=60
    )
    assert result.returncode == 0, result.stderr
