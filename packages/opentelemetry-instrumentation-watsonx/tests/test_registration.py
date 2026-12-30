import sys
from types import ModuleType

import pytest
from opentelemetry.instrumentation import dependencies, watsonx


LEGACY = "ibm-watson-machine-learning"
CURRENT = "ibm-watsonx-ai"
MODULES = {
    LEGACY: "ibm_watson_machine_learning.foundation_models.inference",
    CURRENT: "ibm_watsonx_ai.foundation_models",
}
METHODS = ("__init__", "generate", "generate_text_stream", "get_details")


@pytest.fixture
def sdk_environment(monkeypatch):
    """Provide each distribution and its ModelInference class independently."""
    previous_version = dependencies.version
    monkeypatch.setattr(watsonx.WatsonxInstrumentor, "_instance", None)

    def install(versions, *, inherits_legacy=False):
        def version(distribution):
            if distribution in versions:
                return versions[distribution]
            if distribution in MODULES:
                raise dependencies.PackageNotFoundError(distribution)
            return previous_version(distribution)

        def method(self):
            pass

        monkeypatch.setattr(dependencies, "version", version)
        models = {}
        for sdk, path in MODULES.items():
            if sdk not in versions:
                monkeypatch.setitem(sys.modules, path, None)
                continue
            inherited = sdk == CURRENT and inherits_legacy
            attrs = {name: method for name in (METHODS[1:] if inherited else METHODS)}
            model = type("ModelInference", (models[LEGACY],) if inherited else (), attrs)
            module = ModuleType(path)
            module.ModelInference = models[sdk] = model
            monkeypatch.setitem(sys.modules, path, module)
        return models

    return install


@pytest.mark.parametrize(
    "versions,expected",
    [
        ({CURRENT: "1.9.1"}, {CURRENT}),
        ({LEGACY: "1.0.370"}, {LEGACY}),
        ({LEGACY: "1.0.370", CURRENT: "1.9.1"}, {LEGACY, CURRENT}),
        ({LEGACY: "1.0.332", CURRENT: "1.9.1"}, {CURRENT}),
        ({LEGACY: "1.0.370", CURRENT: "0.0.5"}, {LEGACY}),
        ({}, set()),
    ],
)
def test_registers_only_supported_clients(sdk_environment, versions, expected):
    models = sdk_environment(versions)
    originals = {(sdk, name): getattr(model, name) for sdk, model in models.items() for name in METHODS}
    instrumentor = watsonx.WatsonxInstrumentor()
    try:
        instrumentor.instrument()
        assert instrumentor.is_instrumented_by_opentelemetry == bool(expected)
        for (sdk, name), original in originals.items():
            assert (getattr(models[sdk], name) is not original) == (sdk in expected)
    finally:
        if instrumentor.is_instrumented_by_opentelemetry:
            instrumentor.uninstrument()
    for (sdk, name), original in originals.items():
        assert getattr(models[sdk], name) is original


def test_inherited_constructor_is_wrapped_once(sdk_environment):
    models = sdk_environment({LEGACY: "1.0.370", CURRENT: "0.1.1"}, inherits_legacy=True)
    original = models[CURRENT].__init__
    instrumentor = watsonx.WatsonxInstrumentor()
    try:
        instrumentor.instrument()
        assert "__init__" not in vars(models[CURRENT])
        assert models[CURRENT].__init__.__wrapped__ is original
        assert hasattr(models[CURRENT].generate, "__wrapped__")
    finally:
        if instrumentor.is_instrumented_by_opentelemetry:
            instrumentor.uninstrument()
    assert models[CURRENT].__init__ is original
    assert "__init__" not in vars(models[CURRENT])


def test_partial_registration_restores_wrapped_methods(sdk_environment, monkeypatch):
    models = sdk_environment({CURRENT: "1.9.1"})
    original = models[CURRENT].__init__
    monkeypatch.delattr(models[CURRENT], "generate")
    instrumentor = watsonx.WatsonxInstrumentor()
    with pytest.raises(AttributeError):
        instrumentor.instrument()
    assert not instrumentor.is_instrumented_by_opentelemetry
    assert models[CURRENT].__init__ is original
