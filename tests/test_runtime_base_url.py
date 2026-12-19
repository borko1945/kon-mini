from kon import config as kon_config
from kon.runtime import ConversationRuntime, default_base_url


def _runtime(monkeypatch, *, base_url=None, default_base_url_value=""):
    monkeypatch.setattr(kon_config.llm, "default_base_url", default_base_url_value)
    return ConversationRuntime(
        cwd="/test/project",
        model="some-model",
        api_key=None,
        base_url=base_url,
        thinking_level="none",
        tools=[],
    )


def test_default_base_url_reads_env(monkeypatch):
    monkeypatch.setenv("KON_BASE_URL", "http://localhost:1234/v1")
    assert default_base_url() == "http://localhost:1234/v1"


def test_default_base_url_unset_is_none(monkeypatch):
    monkeypatch.delenv("KON_BASE_URL", raising=False)
    assert default_base_url() is None


def test_explicit_base_url_wins(monkeypatch):
    monkeypatch.setenv("KON_BASE_URL", "http://localhost:1234/v1")
    rt = _runtime(
        monkeypatch,
        base_url="http://explicit.example.com/v1",
        default_base_url_value="https://config.example.com/v1",
    )
    assert rt._resolved_base_url() == "http://explicit.example.com/v1"


def test_config_default_beats_env(monkeypatch):
    monkeypatch.setenv("KON_BASE_URL", "http://localhost:1234/v1")
    rt = _runtime(monkeypatch, default_base_url_value="https://config.example.com/v1")
    assert rt._resolved_base_url() == "https://config.example.com/v1"


def test_env_used_when_no_explicit_or_config(monkeypatch):
    monkeypatch.setenv("KON_BASE_URL", "http://localhost:1234/v1")
    rt = _runtime(monkeypatch)
    assert rt._resolved_base_url() == "http://localhost:1234/v1"


def test_no_base_url_anywhere_is_none(monkeypatch):
    monkeypatch.delenv("KON_BASE_URL", raising=False)
    rt = _runtime(monkeypatch)
    assert rt._resolved_base_url() is None
