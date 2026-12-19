from kon import config as kon_config
from kon.config import Provider
from kon.llm.base import BaseProvider, LLMStream, ProviderConfig
from kon.llm.models import Model
from kon.providers import Registry
from kon.runtime import ConversationRuntime
from kon.session import Session


class _FakeProvider(BaseProvider):
    name = "fake"

    async def _stream_impl(
        self, messages, *, system_prompt=None, tools=None, temperature=None, max_tokens=None
    ):
        return LLMStream()

    def should_retry_for_error(self, error: Exception) -> bool:
        return False


def _model(model_id: str, provider: str = "local", max_tokens: int = 393216) -> Model:
    return Model(
        id=model_id,
        provider=provider,
        base_url=f"https://{provider}.example.com/v1",
        max_tokens=max_tokens,
        supports_images=True,
        supports_thinking=True,
    )


def _runtime_with_provider(initial_provider: _FakeProvider) -> ConversationRuntime:
    runtime = ConversationRuntime(cwd="/test/project", thinking_level="high", tools=[])
    runtime.provider = initial_provider
    runtime._registry = Registry(
        providers=[
            Provider(name="local", base_url="https://local.example.com/v1", api_key="k"),
            Provider(name="other", base_url="https://other.example.com/v1", api_key="k2"),
        ],
        models=[
            _model("model-a", "local"),
            _model("model-b", "other"),
            _model("model-c", "local"),
        ],
    )
    runtime.session = Session.in_memory("/test/project")
    return runtime


def test_switch_model_recreates_provider_when_provider_changes(monkeypatch):
    initial = _FakeProvider(
        ProviderConfig(base_url="https://local.example.com/v1", model="model-a", api_key="k")
    )
    runtime = _runtime_with_provider(initial)
    created = []

    def fake_create(config):
        created.append(config)
        return _FakeProvider(config)

    monkeypatch.setattr("kon.runtime.create_provider", fake_create)
    runtime.switch_model(_model("model-b", "other"))
    assert len(created) == 1
    assert runtime.provider is not initial
    assert runtime.provider is not None
    assert runtime.provider.config.base_url == "https://other.example.com/v1"
    assert runtime.provider.config.api_key == "k2"
    assert runtime.provider.config.model == "model-b"
    assert runtime.model == "other/model-b"


def test_switch_model_reuses_provider_within_same_provider(monkeypatch):
    initial = _FakeProvider(
        ProviderConfig(base_url="https://local.example.com/v1", model="model-a", api_key="k")
    )
    runtime = _runtime_with_provider(initial)

    def fail_create(config):
        raise AssertionError("provider should not be recreated")

    monkeypatch.setattr("kon.runtime.create_provider", fail_create)
    runtime.switch_model(_model("model-c", "local"))
    assert runtime.provider is initial
    assert runtime.provider is not None
    assert runtime.provider.config.model == "model-c"
    assert runtime.model == "local/model-c"


def test_switch_model_creates_provider_when_none(monkeypatch):
    runtime = _runtime_with_provider(_FakeProvider(ProviderConfig(model="x")))
    runtime.provider = None
    monkeypatch.setattr("kon.runtime.create_provider", lambda c: _FakeProvider(c))
    runtime.switch_model(_model("model-b", "other"))
    assert runtime.provider is not None
    assert runtime.provider.config.model == "model-b"
    assert runtime.model == "other/model-b"


def test_switch_model_persists_last_used(monkeypatch):
    runtime = _runtime_with_provider(
        _FakeProvider(
            ProviderConfig(base_url="https://local.example.com/v1", model="model-a", api_key="k")
        )
    )
    saved = []
    monkeypatch.setattr(
        "kon.providers.set_last_used_model",
        lambda model, provider=None, thinking_level=None: saved.append(
            (model, provider, thinking_level)
        ),
    )
    monkeypatch.setattr("kon.runtime.create_provider", lambda c: _FakeProvider(c))
    runtime.switch_model(_model("model-b", "other"))
    assert saved == [("model-b", "other", "high")]


def test_list_models_returns_registry_models():
    runtime = _runtime_with_provider(_FakeProvider(ProviderConfig(model="x")))
    assert [m.key for m in runtime.list_models()] == [
        "local/model-a",
        "other/model-b",
        "local/model-c",
    ]


def test_context_window_for_uses_registry():
    runtime = _runtime_with_provider(_FakeProvider(ProviderConfig(model="x")))
    assert runtime.context_window_for("other/model-b") == 128000
    assert runtime.context_window_for("missing/model") is None


def test_load_session_recreates_provider_for_session_provider(tmp_path, monkeypatch):
    monkeypatch.setattr("kon.session.Session.get_sessions_dir", lambda cwd: tmp_path)
    saved = Session.create(
        "/test/project",
        model_id="model-b",
        provider="other",
        base_url="https://other.example.com/v1",
    )
    saved.append_model_change("model-b", provider="other", base_url="https://other.example.com/v1")
    saved.ensure_persisted()
    runtime = _runtime_with_provider(
        _FakeProvider(
            ProviderConfig(base_url="https://local.example.com/v1", model="model-a", api_key="k")
        )
    )
    created = []
    monkeypatch.setattr(
        "kon.runtime.create_provider", lambda c: (created.append(c), _FakeProvider(c))[1]
    )
    assert saved.session_file is not None
    runtime.load_session(saved.session_file)
    assert len(created) == 1
    assert runtime.model == "other/model-b"
    assert runtime.provider is not None
    assert runtime.provider.config.model == "model-b"


def _init_runtime(
    monkeypatch,
    tmp_path,
    *,
    by_provider,
    last_used=None,
    create=None,
    providers=None,
    last_used_thinking="",
):
    monkeypatch.setattr("kon.session.Session.get_sessions_dir", lambda cwd: tmp_path)
    providers = providers or [
        Provider(name="local", base_url="https://local.example.com/v1", api_key="k"),
        Provider(name="other", base_url="https://other.example.com/v1", api_key="k2"),
    ]
    kon_config.llm.providers = providers
    kon_config.llm.last_used_provider = last_used[0] if last_used else ""
    kon_config.llm.last_used_model = last_used[1] if last_used else ""
    kon_config.llm.last_used_thinking_level = last_used_thinking

    def fake_discover(**kwargs):
        return [_model(m, kwargs["provider"]) for m in by_provider.get(kwargs["provider"], [])]

    monkeypatch.setattr("kon.providers.discover_models", fake_discover)
    monkeypatch.setattr(
        "kon.runtime.create_provider", create or (lambda config: _FakeProvider(config))
    )
    return ConversationRuntime(cwd=str(tmp_path), thinking_level="high", tools=[])


def test_initialize_prefers_last_used_model(tmp_path, monkeypatch):
    runtime = _init_runtime(
        monkeypatch,
        tmp_path,
        by_provider={"local": ["model-a"], "other": ["model-b"]},
        last_used=("other", "model-b"),
    )
    result = runtime.initialize()
    assert result.provider_error is None
    assert runtime.model == "other/model-b"
    assert runtime.provider is not None
    assert runtime.provider.config.model == "model-b"
    assert runtime.provider.config.base_url == "https://other.example.com/v1"


def test_initialize_persists_chosen_model(tmp_path, monkeypatch):
    saved = []
    monkeypatch.setattr(
        "kon.providers.set_last_used_model",
        lambda model, provider=None, thinking_level=None: saved.append(
            (model, provider, thinking_level)
        ),
    )
    runtime = _init_runtime(
        monkeypatch, tmp_path, by_provider={"local": ["model-a"], "other": ["model-b"]}
    )
    runtime.initialize()
    assert runtime.model == "local/model-a"
    assert saved == [("model-a", "local", "high")]


def test_initialize_persists_model_when_provider_creation_fails(tmp_path, monkeypatch):
    saved = []
    monkeypatch.setattr(
        "kon.providers.set_last_used_model",
        lambda model, provider=None, thinking_level=None: saved.append(
            (model, provider, thinking_level)
        ),
    )

    def boom(config):
        raise ValueError("nope")

    runtime = _init_runtime(monkeypatch, tmp_path, by_provider={"local": ["model-a"]}, create=boom)
    result = runtime.initialize()
    assert result.provider_error == "nope"
    assert runtime.model == "local/model-a"
    assert saved == [("model-a", "local", "high")]


def test_initialize_continue_recent_uses_global_last_used(tmp_path, monkeypatch):
    runtime = _init_runtime(
        monkeypatch,
        tmp_path,
        by_provider={"local": ["model-a"], "other": ["model-b"]},
        last_used=("other", "model-b"),
    )
    runtime.initialize(continue_recent=True)
    assert runtime.model == "other/model-b"


def test_initialize_down_provider_uses_last_used_and_warns(tmp_path, monkeypatch):
    runtime = _init_runtime(
        monkeypatch,
        tmp_path,
        by_provider={"up": ["m1"]},
        last_used=("down", "only-here"),
        providers=[
            Provider(name="down", base_url="https://down.example.com/v1"),
            Provider(name="up", base_url="https://up.example.com/v1"),
        ],
    )
    result = runtime.initialize()
    assert result.provider_error is None
    assert runtime.model == "down/only-here"
    assert any("down" in w for w in result.warnings)


def test_initialize_deleted_last_used_provider_clears_and_picks_first(tmp_path, monkeypatch):
    cleared = []
    monkeypatch.setattr("kon.providers.clear_last_used_model", lambda: cleared.append(True))
    runtime = _init_runtime(
        monkeypatch, tmp_path, by_provider={"local": ["model-a"]}, last_used=("gone", "model-x")
    )
    runtime.initialize()
    assert runtime.model == "local/model-a"
    assert cleared == [True]


def test_create_session_keeps_down_provider_model(tmp_path, monkeypatch):
    runtime = _init_runtime(
        monkeypatch,
        tmp_path,
        by_provider={"up": ["m1"]},
        last_used=("down", "only-here"),
        providers=[
            Provider(name="down", base_url="https://down.example.com/v1"),
            Provider(name="up", base_url="https://up.example.com/v1"),
        ],
    )
    runtime.initialize()
    session = runtime.create_session()
    assert session.model == ("down", "only-here")


def test_load_session_keeps_current_provider_when_session_provider_deleted(tmp_path, monkeypatch):
    monkeypatch.setattr("kon.session.Session.get_sessions_dir", lambda cwd: tmp_path)
    saved = Session.create(
        "/test/project",
        model_id="gone-model",
        provider="gone",
        base_url="https://gone.example.com/v1",
    )
    saved.ensure_persisted()
    initial = _FakeProvider(
        ProviderConfig(base_url="https://local.example.com/v1", model="model-a", api_key="k")
    )
    runtime = _runtime_with_provider(initial)
    runtime.model = "local/model-a"
    runtime._registry = Registry(
        providers=[Provider(name="local", base_url="https://local.example.com/v1", api_key="k")],
        models=[_model("model-a", "local")],
    )
    monkeypatch.setattr(
        "kon.runtime.create_provider",
        lambda config: (_ for _ in ()).throw(AssertionError("should not recreate")),
    )
    assert saved.session_file is not None
    runtime.load_session(saved.session_file)
    assert runtime.model == "local/model-a"
    assert runtime.provider is initial
    assert runtime.provider is not None
    assert runtime.provider.config.model == "model-a"


def test_initialize_restores_last_used_thinking_level(tmp_path, monkeypatch):
    saved = []
    monkeypatch.setattr(
        "kon.providers.set_last_used_model",
        lambda model, provider=None, thinking_level=None: saved.append(
            (model, provider, thinking_level)
        ),
    )
    runtime = _init_runtime(
        monkeypatch,
        tmp_path,
        by_provider={"local": ["model-a"], "other": ["model-b"]},
        last_used=("local", "model-a"),
        last_used_thinking="low",
    )
    runtime.initialize()
    assert runtime.model == "local/model-a"
    assert runtime.thinking_level == "low"
    assert runtime.provider is not None
    assert runtime.provider.config.thinking_level == "low"
    assert runtime.session is not None
    assert runtime.session.thinking_level == "low"
    assert saved == [("model-a", "local", "low")]


def test_switch_model_persists_current_thinking_level(tmp_path, monkeypatch):
    saved = []
    monkeypatch.setattr(
        "kon.providers.set_last_used_model",
        lambda model, provider=None, thinking_level=None: saved.append(
            (model, provider, thinking_level)
        ),
    )
    runtime = _runtime_with_provider(
        _FakeProvider(
            ProviderConfig(base_url="https://local.example.com/v1", model="model-a", api_key="k")
        )
    )
    monkeypatch.setattr("kon.runtime.create_provider", lambda c: _FakeProvider(c))
    runtime.thinking_level = "low"
    runtime.switch_model(_model("model-b", "other"))
    assert saved == [("model-b", "other", "low")]


def test_set_thinking_level_persists_with_current_model(monkeypatch):
    saved = []
    monkeypatch.setattr(
        "kon.providers.set_last_used_model",
        lambda model, provider=None, thinking_level=None: saved.append(
            (model, provider, thinking_level)
        ),
    )
    runtime = _runtime_with_provider(
        _FakeProvider(
            ProviderConfig(base_url="https://local.example.com/v1", model="model-a", api_key="k")
        )
    )
    runtime.model = "local/model-a"
    runtime.set_thinking_level("low")
    assert runtime.thinking_level == "low"
    assert saved == [("model-a", "local", "low")]
