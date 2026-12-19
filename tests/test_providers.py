from kon import config as kon_config
from kon.config import Provider
from kon.llm.models import Model
from kon.providers import ModelRef, discover_all, failed_warnings, select_initial


def _set_providers(monkeypatch, providers, last_used=None, last_used_thinking=""):
    kon_config.llm.providers = providers
    kon_config.llm.last_used_provider = last_used[0] if last_used else ""
    kon_config.llm.last_used_model = last_used[1] if last_used else ""
    kon_config.llm.last_used_thinking_level = last_used_thinking


def _stub_discovery(monkeypatch, by_provider):
    def fake(**kwargs):
        return [
            Model(id=m, provider=kwargs["provider"], base_url=kwargs["base_url"])
            for m in by_provider.get(kwargs["provider"], [])
        ]

    monkeypatch.setattr("kon.providers.discover_models", fake)


def test_model_ref_parse():
    assert ModelRef.parse("local/llama-3") == ModelRef("local", "llama-3")
    assert ModelRef.parse("local/openai/gpt-4") == ModelRef("local", "openai/gpt-4")
    assert ModelRef.parse("bare") is None
    assert ModelRef.parse("/x") is None
    assert ModelRef.parse(None) is None


def test_discover_all_config_order_and_id_sorted(monkeypatch):
    _set_providers(
        monkeypatch,
        [Provider(name="b", base_url="http://b/v1"), Provider(name="a", base_url="http://a/v1")],
    )
    _stub_discovery(monkeypatch, {"b": ["z", "a"], "a": ["m"]})
    registry = discover_all()
    assert [m.key for m in registry.models] == ["b/a", "b/z", "a/m"]
    assert registry.failed == []


def test_discover_all_reports_failed_providers(monkeypatch):
    _set_providers(
        monkeypatch,
        [
            Provider(name="down", base_url="http://down/v1"),
            Provider(name="up", base_url="http://up/v1"),
        ],
    )
    _stub_discovery(monkeypatch, {"up": ["m1"]})
    registry = discover_all()
    assert registry.failed == ["down"]
    assert [m.key for m in registry.models] == ["up/m1"]
    assert failed_warnings(registry) == ["Provider down did not respond during model discovery"]


def test_select_initial_empty_config(monkeypatch):
    _set_providers(monkeypatch, [])
    model, registry, _ = select_initial("/tmp/nowhere", None)
    assert model is None
    assert registry.models == []


def test_select_initial_prefers_last_used(monkeypatch):
    _set_providers(
        monkeypatch,
        [
            Provider(name="first", base_url="http://first/v1"),
            Provider(name="second", base_url="http://second/v1"),
        ],
        last_used=("second", "big"),
    )
    _stub_discovery(monkeypatch, {"first": ["small"], "second": ["big", "small"]})
    model, _, _ = select_initial("/tmp/nowhere", None)
    assert model is not None
    assert model.key == "second/big"


def test_select_initial_uses_last_used_when_provider_down(monkeypatch):
    _set_providers(
        monkeypatch,
        [
            Provider(name="down", base_url="http://down/v1"),
            Provider(name="up", base_url="http://up/v1"),
        ],
        last_used=("down", "only-here"),
    )
    _stub_discovery(monkeypatch, {"up": ["other"]})
    model, registry, _ = select_initial("/tmp/nowhere", None)
    assert model is not None
    assert model.key == "down/only-here"
    assert registry.failed == ["down"]


def test_select_initial_clears_deleted_last_used_provider(monkeypatch):
    _set_providers(
        monkeypatch, [Provider(name="up", base_url="http://up/v1")], last_used=("gone", "model")
    )
    _stub_discovery(monkeypatch, {"up": ["m1"]})
    cleared = []
    monkeypatch.setattr("kon.providers.clear_last_used_model", lambda: cleared.append(True))
    model, _, _ = select_initial("/tmp/nowhere", None)
    assert model is not None
    assert model.key == "up/m1"
    assert cleared == [True]


def test_select_initial_prefers_session_model(monkeypatch):
    _set_providers(
        monkeypatch,
        [
            Provider(name="first", base_url="http://first/v1"),
            Provider(name="second", base_url="http://second/v1"),
        ],
        last_used=("first", "small"),
    )
    _stub_discovery(monkeypatch, {"first": ["small"], "second": ["big"]})
    model, _, _ = select_initial("/tmp/nowhere", ModelRef("second", "big"))
    assert model is not None
    assert model.key == "second/big"


def test_registry_provider_config_uses_provider_key(monkeypatch):
    _set_providers(monkeypatch, [Provider(name="p", base_url="http://p/v1", api_key="secret")])
    _stub_discovery(monkeypatch, {"p": ["m"]})
    registry = discover_all()
    cfg = registry.provider_config(ModelRef("p", "m"), thinking_level="low")
    assert cfg is not None
    assert cfg.api_key == "secret"
    assert cfg.base_url == "http://p/v1"
    assert cfg.model == "m"


def test_select_initial_returns_persisted_thinking_for_last_used(monkeypatch):
    _set_providers(
        monkeypatch,
        [
            Provider(name="first", base_url="http://first/v1"),
            Provider(name="second", base_url="http://second/v1"),
        ],
        last_used=("second", "big"),
        last_used_thinking="low",
    )
    _stub_discovery(monkeypatch, {"first": ["small"], "second": ["big", "small"]})
    model, _, thinking = select_initial("/tmp/nowhere", None)
    assert model is not None and model.key == "second/big"
    assert thinking == "low"


def test_select_initial_no_persisted_thinking_for_session_ref(monkeypatch):
    _set_providers(
        monkeypatch,
        [
            Provider(name="first", base_url="http://first/v1"),
            Provider(name="second", base_url="http://second/v1"),
        ],
        last_used=("first", "small"),
        last_used_thinking="low",
    )
    _stub_discovery(monkeypatch, {"first": ["small"], "second": ["big"]})
    model, _, thinking = select_initial("/tmp/nowhere", ModelRef("second", "big"))
    assert model is not None and model.key == "second/big"
    assert thinking is None


def test_select_initial_no_persisted_thinking_for_fallback(monkeypatch):
    _set_providers(
        monkeypatch, [Provider(name="first", base_url="http://first/v1")], last_used_thinking="low"
    )
    _stub_discovery(monkeypatch, {"first": ["small"]})
    model, _, thinking = select_initial("/tmp/nowhere", None)
    assert model is not None and model.key == "first/small"
    assert thinking is None
