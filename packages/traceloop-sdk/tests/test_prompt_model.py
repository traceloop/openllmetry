import subprocess
import sys

from traceloop.sdk.prompts.model import RegistryObjectBaseModel


def test_prompt_model_import_emits_no_pydantic_deprecation_warning():
    # Import in a fresh interpreter so the prompt model classes shared with
    # the rest of the test session are not replaced (as importlib.reload would).
    code = (
        "import warnings\n"
        "with warnings.catch_warnings(record=True) as caught:\n"
        "    warnings.simplefilter('always')\n"
        "    import traceloop.sdk.prompts.model\n"
        "deprecations = [\n"
        "    str(w.message)\n"
        "    for w in caught\n"
        "    if issubclass(w.category, DeprecationWarning)\n"
        "    and 'class-based `config`' in str(w.message)\n"
        "]\n"
        "assert deprecations == [], deprecations\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, timeout=60
    )
    assert result.returncode == 0, result.stderr
    assert RegistryObjectBaseModel.model_config.get("arbitrary_types_allowed")
