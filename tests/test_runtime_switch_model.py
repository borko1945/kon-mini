from types import SimpleNamespace

import pytest
from typing import Any, cast

from kon import config as kon_config
from kon.core.types import Message, ToolDefinition
from kon.llm.base import BaseProvider, LLMStream, ProviderConfig
from kon.llm.models import Model
from kon.runtime import ConversationRuntime
from kon.session import Session


class _FakeProvider(BaseProvider):
    name = "fake"

    async def _stream_impl(
        self,
        messages: list[Message],
        *,
        system_prompt: str | None = None,
        tools: list[ToolDefinition] | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> LLMStream:
        return LLMStream()

    def should_retry_for_error(self, error: Exception) -> bool:
        return False


def _model(model_id: str, base_url: str, max_tokens: int = 393216) -> Model:
    return Model(
        id=model_id,
        base_url=base_url,
        max_tokens=max_tokens,
        supports_images=True,
        supports_thinking=True,
        context_window=1048576,
    )


@pytest.fixture(autouse=True)
def _no_config_persist(monkeypatch):
    monkeypatch.setattr("kon.runtime.set_last_used_model", lambda model_id, base_url=None: None)


def _runtime_with_provider(provider: BaseProvider) -> ConversationRuntime:
    runtime = ConversationRuntime(
        cwd="/test/project",
        model=provider.config.model,
        api_key="test-key",
        base_url=None,
        thinking_level="high",
        tools=[],
    )
    runtime.provider = provider
    return runtime


def test_switch_model_recreates_provider_when_base_url_changes(monkeypatch):
    initial_provider = _FakeProvider(
        ProviderConfig(base_url="https://api.example.com/v1", model="model-a")
    )
    runtime = _runtime_with_provider(initial_provider)
    target = _model("model-b", "https://api.other.example.com/v1")

    created_configs: list[ProviderConfig] = []

    def fake_create_provider(config: ProviderConfig) -> BaseProvider:
        created_configs.append(config)
        return _FakeProvider(config)

    monkeypatch.setattr("kon.runtime.create_provider", fake_create_provider)

    runtime.switch_model(target)

    assert len(created_configs) == 1
    assert runtime.provider is not initial_provider
    assert runtime.provider is not None
    assert runtime.provider.config.base_url == "https://api.other.example.com/v1"
    assert runtime.provider.config.model == "model-b"
    assert runtime.model == "model-b"


def test_switch_model_reuses_provider_when_base_url_is_unchanged(monkeypatch):
    initial_provider = _FakeProvider(
        ProviderConfig(base_url="https://api.example.com/v1", model="model-a")
    )
    runtime = _runtime_with_provider(initial_provider)
    target = _model("model-b", "https://api.example.com/v1")

    def fail_create_provider(config: ProviderConfig) -> BaseProvider:
        raise AssertionError("provider should not be recreated")

    monkeypatch.setattr("kon.runtime.create_provider", fail_create_provider)

    runtime.switch_model(target)

    assert runtime.provider is initial_provider
    provider = runtime.provider
    assert provider is not None
    assert provider.config.base_url == "https://api.example.com/v1"
    assert provider.config.model == "model-b"


def test_switch_model_uses_discovered_model_base_url(monkeypatch):
    monkeypatch.setattr(kon_config.llm, "default_base_url", "https://proxy.example.com/v1")
    initial_provider = _FakeProvider(
        ProviderConfig(base_url="https://api.example.com/v1", model="model-a")
    )
    runtime = _runtime_with_provider(initial_provider)
    # The discovered model's own endpoint wins over the config default.
    target = _model("model-b", "https://api.other.example.com/v1")

    created_configs: list[ProviderConfig] = []

    def fake_create_provider(config: ProviderConfig) -> BaseProvider:
        created_configs.append(config)
        return _FakeProvider(config)

    monkeypatch.setattr("kon.runtime.create_provider", fake_create_provider)

    runtime.switch_model(target)

    assert len(created_configs) == 1
    assert runtime.provider is not None
    assert runtime.provider.config.base_url == "https://api.other.example.com/v1"


def test_switch_model_explicit_base_url_wins(monkeypatch):
    initial_provider = _FakeProvider(
        ProviderConfig(base_url="http://localhost:11434/v1", model="model-a")
    )
    runtime = ConversationRuntime(
        cwd="/test/project",
        model=initial_provider.config.model,
        api_key="test-key",
        base_url="http://localhost:11434/v1",
        thinking_level="high",
        tools=[],
    )
    runtime.provider = initial_provider
    target = _model("model-b", "https://api.other.example.com/v1")

    created_configs: list[ProviderConfig] = []

    def fake_create_provider(config: ProviderConfig) -> BaseProvider:
        created_configs.append(config)
        return _FakeProvider(config)

    monkeypatch.setattr("kon.runtime.create_provider", fake_create_provider)

    runtime.switch_model(target)

    # The explicit base URL matches the current provider, so it is reused
    # with the explicit URL preserved rather than the model's endpoint.
    assert created_configs == []
    assert runtime.provider is initial_provider
    assert runtime.provider.config.base_url == "http://localhost:11434/v1"
    assert runtime.provider.config.model == "model-b"


def test_switch_model_creates_provider_when_provider_is_none(monkeypatch):
    runtime = ConversationRuntime(
        cwd="/test/project",
        model="model-a",
        api_key="test-key",
        base_url=None,
        thinking_level="high",
        tools=[],
    )
    assert runtime.provider is None

    target = _model("model-b", "https://api.example.com/v1")

    created: list[ProviderConfig] = []

    def fake_create_provider(config: ProviderConfig) -> BaseProvider:
        created.append(config)
        return _FakeProvider(config)

    monkeypatch.setattr("kon.runtime.create_provider", fake_create_provider)

    runtime.switch_model(target)

    assert len(created) == 1
    assert runtime.provider is not None
    assert runtime.provider.config.model == "model-b"
    assert runtime.model == "model-b"


def test_load_session_reuses_existing_provider_when_base_url_matches(tmp_path, monkeypatch):
    monkeypatch.setattr("kon.session.Session.get_sessions_dir", lambda cwd: tmp_path)

    saved = Session.create(
        "/test/project", model_id="custom-model", thinking_level="high", system_prompt="prompt"
    )
    saved.append_model_change("custom-model", "https://example.invalid")
    assert saved.session_file is not None
    saved.ensure_persisted()

    initial_provider = _FakeProvider(
        ProviderConfig(base_url="https://example.invalid", model="custom-model")
    )
    runtime = _runtime_with_provider(initial_provider)

    def fail_create_provider(config: ProviderConfig) -> BaseProvider:
        raise AssertionError("provider should not be recreated")

    monkeypatch.setattr("kon.runtime.create_provider", fail_create_provider)

    loaded = runtime.load_session(saved.session_file)

    assert loaded.id == saved.id
    assert runtime.provider is initial_provider
    assert runtime.model == "custom-model"


def test_load_session_recreates_provider_when_base_url_changes(tmp_path, monkeypatch):
    monkeypatch.setattr("kon.session.Session.get_sessions_dir", lambda cwd: tmp_path)

    saved = Session.create(
        "/test/project", model_id="model-b", thinking_level="high", system_prompt="prompt"
    )
    saved.append_model_change("model-b", "https://api.other.example.com/v1")
    assert saved.session_file is not None
    saved.ensure_persisted()

    initial_provider = _FakeProvider(
        ProviderConfig(base_url="https://api.example.com/v1", model="model-a")
    )
    runtime = _runtime_with_provider(initial_provider)

    created: list[ProviderConfig] = []

    def fake_create_provider(config: ProviderConfig) -> BaseProvider:
        created.append(config)
        return _FakeProvider(config)

    monkeypatch.setattr("kon.runtime.create_provider", fake_create_provider)

    runtime.load_session(saved.session_file)

    assert len(created) == 1
    assert runtime.provider is not initial_provider
    assert runtime.provider is not None
    assert runtime.provider.config.base_url == "https://api.other.example.com/v1"
    assert runtime.model == "model-b"


def test_provider_config_prefers_discovered_max_tokens():
    runtime = ConversationRuntime(
        cwd="/test/project",
        model="model-b",
        api_key="test-key",
        base_url=None,
        thinking_level="high",
        tools=[],
    )
    assert runtime._provider_config(model="model-b", base_url=None).max_tokens == 16384
    runtime._discovered["model-b"] = _model("model-b", "https://api.example.com/v1")
    assert runtime._provider_config(model="model-b", base_url=None).max_tokens == 393216


def test_list_models_returns_only_discovered():
    runtime = ConversationRuntime(
        cwd="/test/project",
        model="model-b",
        api_key="test-key",
        base_url=None,
        thinking_level="high",
        tools=[],
    )
    runtime._discovered["model-b"] = _model("model-b", "https://api.example.com/v1")
    runtime._discovered["local-model"] = _model("local-model", "http://localhost:8000/v1")
    assert {m.id for m in runtime.list_models()} == {"model-b", "local-model"}


def test_switch_model_reuse_uses_discovered_max_tokens(monkeypatch):
    initial_provider = _FakeProvider(
        ProviderConfig(base_url="https://api.example.com/v1", model="model-a")
    )
    runtime = _runtime_with_provider(initial_provider)
    target = _model("model-b", "https://api.example.com/v1")
    runtime._discovered["model-b"] = target
    monkeypatch.setattr(
        "kon.runtime.create_provider",
        lambda *_: (_ for _ in ()).throw(AssertionError("provider should not be recreated")),
    )
    runtime.switch_model(target)
    assert runtime.provider is initial_provider
    assert runtime.provider is not None
    assert runtime.provider.config.max_tokens == 393216


def test_prepare_for_run_prefers_discovered_context():
    provider = _FakeProvider(
        ProviderConfig(base_url="https://api.example.com/v1", model="model-b")
    )
    runtime = _runtime_with_provider(provider)
    runtime._discovered["model-b"] = _model("model-b", "https://api.example.com/v1")
    runtime.session = cast(Session, SimpleNamespace())
    runtime.agent = cast(
        Any, SimpleNamespace(config=SimpleNamespace(context_window=None, max_output_tokens=None))
    )
    agent = runtime.prepare_for_run()
    assert agent is not None
    assert agent.config.context_window == 1048576
    assert agent.config.max_output_tokens == 393216


def test_initialize_discovers_models_for_effective_base_url(tmp_path, monkeypatch):
    monkeypatch.setattr("kon.session.Session.get_sessions_dir", lambda cwd: tmp_path)
    discovered = _model("model-b", "http://localhost:8000/v1")
    calls = []

    def fake_discover(**kwargs):
        calls.append(kwargs)
        return [discovered]

    created = []

    def fake_create_provider(config):
        created.append(config)
        return _FakeProvider(config)

    monkeypatch.setattr("kon.runtime.discover_models", fake_discover)
    monkeypatch.setattr("kon.runtime.create_provider", fake_create_provider)
    runtime = ConversationRuntime(
        cwd=str(tmp_path),
        model="model-b",
        api_key=None,
        base_url="http://localhost:8000/v1",
        thinking_level="high",
        tools=[],
    )
    runtime.initialize()

    assert calls[0]["base_url"] == "http://localhost:8000/v1"
    assert "provider" not in calls[0]
    assert created[0].max_tokens == 393216
    assert runtime._discovered["model-b"] is discovered
    assert "model-b" in {m.id for m in runtime.list_models()}


def test_initialize_skips_discovery_without_base_url(tmp_path, monkeypatch):
    monkeypatch.setattr("kon.session.Session.get_sessions_dir", lambda cwd: tmp_path)
    calls = []

    def fake_discover(**kwargs):
        calls.append(kwargs)
        return []

    monkeypatch.setattr("kon.runtime.discover_models", fake_discover)
    monkeypatch.setattr("kon.runtime.create_provider", lambda config: _FakeProvider(config))
    runtime = ConversationRuntime(
        cwd=str(tmp_path),
        model="some-model",
        api_key=None,
        base_url=None,
        thinking_level="high",
        tools=[],
    )
    runtime.initialize()

    assert calls == []
    # The provider itself still relies on the SDK default (base_url None).
    assert runtime.provider is not None
    assert runtime.provider.config.base_url is None


def test_initialize_prefers_last_used_model(tmp_path, monkeypatch):
    monkeypatch.setattr("kon.session.Session.get_sessions_dir", lambda cwd: tmp_path)
    saved = Session.create(
        "/test/project", model_id="model-b", thinking_level="high", system_prompt="prompt"
    )
    saved.append_model_change("model-b", "https://api.example.com/v1")
    assert saved.session_file is not None
    saved.ensure_persisted()

    monkeypatch.setattr(
        "kon.runtime.discover_models",
        lambda **kwargs: [
            _model("model-a", "https://api.example.com/v1"),
            _model("model-b", "https://api.example.com/v1"),
        ],
    )
    monkeypatch.setattr("kon.runtime.create_provider", lambda config: _FakeProvider(config))
    runtime = ConversationRuntime(
        cwd=str(tmp_path),
        model=None,
        api_key=None,
        base_url="https://api.example.com/v1",
        thinking_level="high",
        tools=[],
    )
    result = runtime.initialize()

    assert result.provider_error is None
    assert runtime.model == "model-b"


def test_context_window_for_returns_discovered_window():
    runtime = _runtime_with_provider(
        _FakeProvider(ProviderConfig(base_url="https://api.example.com/v1", model="model-a"))
    )
    discovered = _model("muse-glimmer-1.5-30b-xtx-vulkan", "https://api.example.com/v1")
    runtime._discovered = {discovered.id: discovered}
    assert runtime.context_window_for(discovered.id) == 1048576
    assert runtime.context_window_for("unknown") is None


def test_initialize_prefers_config_last_used_model(tmp_path, monkeypatch):
    from types import SimpleNamespace

    monkeypatch.setattr("kon.session.Session.get_sessions_dir", lambda cwd: tmp_path)
    saved = Session.create(
        "/test/project", model_id="model-b", thinking_level="high", system_prompt="prompt"
    )
    saved.append_model_change("model-b", "https://api.example.com/v1")
    saved.ensure_persisted()
    monkeypatch.setattr(
        "kon.runtime.kon_config",
        SimpleNamespace(llm=SimpleNamespace(last_used_model="model-a", default_base_url="")),
    )
    monkeypatch.setattr(
        "kon.runtime.discover_models",
        lambda **kwargs: [
            _model("model-a", "https://api.example.com/v1"),
            _model("model-b", "https://api.example.com/v1"),
        ],
    )
    monkeypatch.setattr("kon.runtime.create_provider", lambda config: _FakeProvider(config))
    runtime = ConversationRuntime(
        cwd=str(tmp_path),
        model=None,
        api_key=None,
        base_url="https://api.example.com/v1",
        thinking_level="high",
        tools=[],
    )
    assert runtime.initialize().provider_error is None
    assert runtime.model == "model-a"


def test_initialize_persists_chosen_model(tmp_path, monkeypatch):
    monkeypatch.setattr("kon.session.Session.get_sessions_dir", lambda cwd: tmp_path)
    persisted = []
    monkeypatch.setattr(
        "kon.runtime.set_last_used_model",
        lambda model_id, base_url=None: persisted.append((model_id, base_url)),
    )
    monkeypatch.setattr(
        "kon.runtime.discover_models",
        lambda **kwargs: [_model("model-a", "https://api.example.com/v1")],
    )
    monkeypatch.setattr("kon.runtime.create_provider", lambda config: _FakeProvider(config))
    runtime = ConversationRuntime(
        cwd=str(tmp_path),
        model="model-a",
        api_key=None,
        base_url="https://api.example.com/v1",
        thinking_level="high",
        tools=[],
    )
    assert runtime.initialize().provider_error is None
    assert persisted == [("model-a", "https://api.example.com/v1")]


def test_initialize_falls_back_when_config_model_not_discovered(tmp_path, monkeypatch):
    from types import SimpleNamespace

    monkeypatch.setattr("kon.session.Session.get_sessions_dir", lambda cwd: tmp_path)
    saved = Session.create(
        "/test/project", model_id="model-b", thinking_level="high", system_prompt="prompt"
    )
    saved.append_model_change("model-b", "https://api.example.com/v1")
    saved.ensure_persisted()
    monkeypatch.setattr(
        "kon.runtime.kon_config",
        SimpleNamespace(llm=SimpleNamespace(last_used_model="model-z", default_base_url="")),
    )
    monkeypatch.setattr(
        "kon.runtime.discover_models",
        lambda **kwargs: [
            _model("model-a", "https://api.example.com/v1"),
            _model("model-b", "https://api.example.com/v1"),
        ],
    )
    monkeypatch.setattr("kon.runtime.create_provider", lambda config: _FakeProvider(config))
    runtime = ConversationRuntime(
        cwd=str(tmp_path),
        model=None,
        api_key=None,
        base_url="https://api.example.com/v1",
        thinking_level="high",
        tools=[],
    )
    assert runtime.initialize().provider_error is None
    assert runtime.model == "model-b"


def test_switch_model_persists_last_used_model(monkeypatch):
    runtime = _runtime_with_provider(
        _FakeProvider(ProviderConfig(base_url="https://api.example.com/v1", model="model-a"))
    )
    persisted = []
    monkeypatch.setattr(
        "kon.runtime.set_last_used_model",
        lambda model_id, base_url=None: persisted.append((model_id, base_url)),
    )
    runtime.switch_model(_model("model-b", "https://api.example.com/v1"))
    assert persisted == [("model-b", "https://api.example.com/v1")]


def test_initialize_rediscovers_last_used_model_from_stored_base_url(tmp_path, monkeypatch):
    monkeypatch.setattr("kon.session.Session.get_sessions_dir", lambda cwd: tmp_path)
    monkeypatch.setattr(
        "kon.runtime.kon_config",
        SimpleNamespace(
            llm=SimpleNamespace(
                last_used_model="model-b",
                last_used_base_url="https://other.example.com/v1",
                default_base_url="https://api.example.com/v1",
            )
        ),
    )

    def discover(**kwargs):
        if kwargs["base_url"] == "https://other.example.com/v1":
            return [_model("model-b", "https://other.example.com/v1")]
        return [_model("model-a", "https://api.example.com/v1")]

    monkeypatch.setattr("kon.runtime.discover_models", discover)
    monkeypatch.setattr("kon.runtime.create_provider", lambda config: _FakeProvider(config))
    runtime = ConversationRuntime(
        cwd=str(tmp_path), model=None, api_key=None, base_url=None, thinking_level="high", tools=[]
    )
    assert runtime.initialize().provider_error is None
    assert runtime.model == "model-b"
    assert runtime.provider.config.base_url == "https://other.example.com/v1"


def test_initialize_persists_model_when_provider_creation_fails(tmp_path, monkeypatch):
    monkeypatch.setattr("kon.session.Session.get_sessions_dir", lambda cwd: tmp_path)
    persisted = []
    monkeypatch.setattr(
        "kon.runtime.set_last_used_model",
        lambda model_id, base_url=None: persisted.append((model_id, base_url)),
    )
    monkeypatch.setattr(
        "kon.runtime.discover_models",
        lambda **kwargs: [_model("model-a", "https://api.example.com/v1")],
    )

    def failing_provider(config):
        raise ValueError("No API key found")

    monkeypatch.setattr("kon.runtime.create_provider", failing_provider)
    runtime = ConversationRuntime(
        cwd=str(tmp_path),
        model=None,
        api_key=None,
        base_url="https://api.example.com/v1",
        thinking_level="high",
        tools=[],
    )
    assert runtime.initialize().provider_error == "No API key found"
    assert runtime.model == "model-a"
    assert persisted == [("model-a", "https://api.example.com/v1")]


def test_initialize_continue_recent_in_new_directory_uses_global_last_used(tmp_path, monkeypatch):
    monkeypatch.setattr("kon.session.Session.get_sessions_dir", lambda cwd: tmp_path)
    monkeypatch.setattr(
        "kon.runtime.kon_config",
        SimpleNamespace(llm=SimpleNamespace(last_used_model="model-b", default_base_url="")),
    )
    monkeypatch.setattr(
        "kon.runtime.discover_models",
        lambda **kwargs: [
            _model("model-a", "https://api.example.com/v1"),
            _model("model-b", "https://api.example.com/v1"),
        ],
    )
    monkeypatch.setattr("kon.runtime.create_provider", lambda config: _FakeProvider(config))
    runtime = ConversationRuntime(
        cwd=str(tmp_path),
        model=None,
        api_key=None,
        base_url="https://api.example.com/v1",
        thinking_level="high",
        tools=[],
    )
    assert runtime.initialize(continue_recent=True).provider_error is None
    assert runtime.model == "model-b"


def test_initialize_fallback_does_not_overwrite_global_last_used(tmp_path, monkeypatch):
    monkeypatch.setattr("kon.session.Session.get_sessions_dir", lambda cwd: tmp_path)
    persisted = []
    monkeypatch.setattr(
        "kon.runtime.set_last_used_model",
        lambda model_id, base_url=None: persisted.append((model_id, base_url)),
    )
    monkeypatch.setattr(
        "kon.runtime.kon_config",
        SimpleNamespace(
            llm=SimpleNamespace(
                last_used_model="model-z",
                last_used_base_url="https://other.example.com/v1",
                default_base_url="",
            )
        ),
    )

    def discover(**kwargs):
        # Stored endpoint is unreachable / no longer lists the model.
        if kwargs["base_url"] == "https://other.example.com/v1":
            return []
        return [_model("model-a", "https://api.example.com/v1")]

    monkeypatch.setattr("kon.runtime.discover_models", discover)
    monkeypatch.setattr("kon.runtime.create_provider", lambda config: _FakeProvider(config))
    runtime = ConversationRuntime(
        cwd=str(tmp_path),
        model=None,
        api_key=None,
        base_url="https://api.example.com/v1",
        thinking_level="high",
        tools=[],
    )
    assert runtime.initialize().provider_error is None
    # Falls back to the first discovered model for this run...
    assert runtime.model == "model-a"
    # ...but does not clobber the stored global last-used model.
    assert persisted == []


def test_initialize_explicit_model_beats_resumed_session_model(tmp_path, monkeypatch):
    monkeypatch.setattr("kon.session.Session.get_sessions_dir", lambda cwd: tmp_path)
    saved = Session.create(
        "/test/project", model_id="model-b", thinking_level="high", system_prompt="prompt"
    )
    saved.append_model_change("model-b", "https://api.example.com/v1")
    saved.ensure_persisted()
    monkeypatch.setattr(
        "kon.runtime.discover_models",
        lambda **kwargs: [
            _model("model-a", "https://api.example.com/v1"),
            _model("model-b", "https://api.example.com/v1"),
        ],
    )
    monkeypatch.setattr("kon.runtime.create_provider", lambda config: _FakeProvider(config))
    runtime = ConversationRuntime(
        cwd=str(tmp_path),
        model="model-a",
        api_key=None,
        base_url="https://api.example.com/v1",
        thinking_level="high",
        tools=[],
    )
    assert runtime.initialize(resume_session=saved.id).provider_error is None
    assert runtime.model == "model-a"
