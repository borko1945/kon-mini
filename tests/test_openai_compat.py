from typing import Any, cast

import pytest

from kon.llm.base import ProviderConfig, is_local_base_url
from kon.llm.providers.openai_completions import (
    OpenAICompletionsProvider,
    _detect_compat,
    _supports_developer_role,
)


def test_supports_developer_role_for_openai_api() -> None:
    assert _supports_developer_role("https://api.openai.com/v1") is True


def test_supports_developer_role_defaults_to_openai_when_unset() -> None:
    assert _supports_developer_role(None) is True


def test_supports_developer_role_for_local_openai_compatible_api() -> None:
    assert _supports_developer_role("http://127.0.0.1:1234/v1") is False


def test_supports_developer_role_for_other_hosts() -> None:
    assert _supports_developer_role("https://api.example.com/v1") is False


def test_openai_completions_uses_system_for_local_api() -> None:
    provider = OpenAICompletionsProvider(
        ProviderConfig(
            api_key="test-key",
            base_url="http://127.0.0.1:1234/v1",
            model="some-model",
            thinking_level="medium",
        )
    )

    messages = provider._convert_messages([], "You are helpful")

    assert messages[0]["role"] == "system"
    assert messages[0]["content"] == "You are helpful"


def test_openai_completions_uses_developer_for_openai_api() -> None:
    provider = OpenAICompletionsProvider(
        ProviderConfig(
            api_key="test-key",
            base_url="https://api.openai.com/v1",
            model="gpt-5",
            thinking_level="medium",
        )
    )

    messages = provider._convert_messages([], "You are helpful")

    assert messages[0]["role"] == "developer"
    assert messages[0]["content"] == "You are helpful"


class _EmptyAsyncIterator:
    def __aiter__(self):
        return self

    async def __anext__(self):
        raise StopAsyncIteration


class _DummyChatCompletions:
    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    async def create(self, **kwargs):
        self.calls.append(kwargs)
        return _EmptyAsyncIterator()


def _dummy_client(provider: OpenAICompletionsProvider) -> _DummyChatCompletions:
    dummy_chat = _DummyChatCompletions()
    provider._client = cast(
        Any,
        type("DummyClient", (), {"chat": type("DummyChat", (), {"completions": dummy_chat})()})(),
    )
    return dummy_chat


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("thinking_level", "reasoning_effort"),
    [
        ("none", None),
        ("minimal", "minimal"),
        ("low", "low"),
        ("medium", "medium"),
        ("high", "high"),
        ("xhigh", "high"),
    ],
)
async def test_openai_completions_reasoning_effort_is_generic(
    thinking_level: str, reasoning_effort: str | None
) -> None:
    provider = OpenAICompletionsProvider(
        ProviderConfig(
            api_key="test-key",
            base_url="https://api.example.com/v1",
            model="some-model",
            thinking_level=thinking_level,
        )
    )
    dummy_chat = _dummy_client(provider)

    stream = await provider._stream_impl(messages=[])
    async for _ in stream:
        pass

    kwargs = dummy_chat.calls[0]
    assert kwargs["max_completion_tokens"] == provider.config.max_tokens
    # Non-OpenAI endpoints must not receive the OpenAI-only store field.
    assert "store" not in kwargs
    assert "extra_body" not in kwargs
    if reasoning_effort is None:
        assert "reasoning_effort" not in kwargs
    else:
        assert kwargs["reasoning_effort"] == reasoning_effort


def test_detect_compat_maps_deepseek_and_zai_efforts() -> None:
    deepseek = _detect_compat("https://api.deepseek.com", "deepseek-flash")
    assert deepseek.thinking_format == "deepseek"
    assert deepseek.reasoning_effort_map["xhigh"] == "high"
    assert deepseek.reasoning_effort_map["max"] == "max"
    assert deepseek.supports_store is False

    zai = _detect_compat("https://api.z.ai/api/coding/paas/v4", "glm-5.3-flash")
    assert zai.thinking_format == "zai"
    assert zai.reasoning_effort_map["xhigh"] == "max"
    assert zai.supports_reasoning_effort is False

    generic = _detect_compat("https://api.example.com/v1", "some-model")
    assert generic.thinking_format == "openai"
    assert generic.supports_store is False
    assert _detect_compat("https://api.openai.com/v1", "gpt-5").supports_store is True
    assert _detect_compat(None, "gpt-5").supports_store is True


def test_detect_compat_uses_llama_gemma_for_local_gemma_models() -> None:
    compat = _detect_compat("http://127.0.0.1:1234/v1", "unsloth/gemma-4-26B-A4B-it-GGUF")
    assert compat.thinking_format == "llama_gemma"
    assert compat.supports_reasoning_effort is False


def test_openai_completions_prefixes_think_token_for_local_gemma() -> None:
    provider = OpenAICompletionsProvider(
        ProviderConfig(
            api_key="test-key",
            base_url="http://127.0.0.1:1234/v1",
            model="unsloth/gemma-4-26B-A4B-it-GGUF",
            thinking_level="medium",
        )
    )
    messages = provider._convert_messages(
        [], "You are helpful", _detect_compat(provider.config.base_url, provider.config.model)
    )
    assert messages[0]["role"] == "system"
    assert messages[0]["content"] == "< |think|>You are helpful"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("thinking_level", "thinking_type", "reasoning_effort"),
    [
        ("none", "disabled", None),
        ("medium", "enabled", "high"),
        ("xhigh", "enabled", "high"),
        ("max", "enabled", "max"),
    ],
)
async def test_openai_completions_configures_deepseek_thinking(
    thinking_level: str, thinking_type: str, reasoning_effort: str | None
) -> None:
    provider = OpenAICompletionsProvider(
        ProviderConfig(
            api_key="test-key",
            base_url="https://api.deepseek.com",
            model="deepseek-flash",
            thinking_level=thinking_level,
        )
    )
    dummy_chat = _dummy_client(provider)
    stream = await provider._stream_impl(messages=[])
    async for _ in stream:
        pass
    kwargs = dummy_chat.calls[0]
    assert kwargs["extra_body"] == {"thinking": {"type": thinking_type}}
    assert "store" not in kwargs
    if reasoning_effort is None:
        assert "reasoning_effort" not in kwargs
    else:
        assert kwargs["reasoning_effort"] == reasoning_effort


@pytest.mark.asyncio
async def test_openai_completions_sends_enable_thinking_for_local_gemma() -> None:
    provider = OpenAICompletionsProvider(
        ProviderConfig(
            api_key="test-key",
            base_url="http://127.0.0.1:1234/v1",
            model="unsloth/gemma-4-26B-A4B-it-GGUF",
            thinking_level="medium",
        )
    )
    dummy_chat = _dummy_client(provider)
    stream = await provider._stream_impl(messages=[], system_prompt="You are helpful")
    async for _ in stream:
        pass
    kwargs = dummy_chat.calls[0]
    assert kwargs["extra_body"] == {"enable_thinking": True}
    assert "reasoning_effort" not in kwargs
    assert kwargs["messages"][0]["content"] == "< |think|>You are helpful"


def test_openai_completions_empty_key_uses_placeholder() -> None:
    provider = OpenAICompletionsProvider(
        ProviderConfig(base_url="https://api.example.com/v1", model="some-model", api_key=None)
    )
    assert provider._client.api_key == "kon-local"


@pytest.mark.parametrize(
    ("base_url", "expected"),
    [
        ("http://127.0.0.1:8080/v1", True),
        ("http://localhost:8080/v1", True),
        ("http://192.168.1.10:8080/v1", True),
        ("https://api.openai.com/v1", False),
        (None, False),
    ],
)
def test_is_local_base_url(base_url: str | None, expected: bool) -> None:
    assert is_local_base_url(base_url) is expected


@pytest.mark.asyncio
async def test_openai_completions_sends_prompt_cache_key_only_for_openai() -> None:
    openai_provider = OpenAICompletionsProvider(
        ProviderConfig(
            api_key="test-key",
            base_url="https://api.openai.com/v1",
            model="gpt-5",
            session_id="sess-123",
        )
    )
    openai_chat = _dummy_client(openai_provider)
    stream = await openai_provider._stream_impl(messages=[])
    async for _ in stream:
        pass
    assert openai_chat.calls[0]["prompt_cache_key"] == "sess-123"

    other_provider = OpenAICompletionsProvider(
        ProviderConfig(
            api_key="test-key",
            base_url="https://api.example.com/v1",
            model="some-model",
            session_id="sess-123",
        )
    )
    other_chat = _dummy_client(other_provider)
    stream = await other_provider._stream_impl(messages=[])
    async for _ in stream:
        pass
    assert "prompt_cache_key" not in other_chat.calls[0]


@pytest.mark.asyncio
async def test_openai_completions_does_not_double_count_cache_write_tokens() -> None:
    from types import SimpleNamespace

    provider = OpenAICompletionsProvider(
        ProviderConfig(
            api_key="test-key", base_url="https://api.example.com/v1", model="some-model"
        )
    )

    chunk = SimpleNamespace(
        id="chatcmpl-1",
        choices=[],
        usage=SimpleNamespace(
            prompt_tokens=10_000,
            completion_tokens=200,
            prompt_tokens_details=SimpleNamespace(cached_tokens=2_000, cache_write_tokens=6_000),
        ),
    )

    class _OneChunkAsyncIterator:
        def __init__(self) -> None:
            self._done = False

        def __aiter__(self):
            return self

        async def __anext__(self):
            if self._done:
                raise StopAsyncIteration
            self._done = True
            return chunk

    class _UsageChat:
        async def create(self, **kwargs):
            return _OneChunkAsyncIterator()

    provider._client = cast(
        Any,
        type(
            "DummyClient", (), {"chat": type("DummyChat", (), {"completions": _UsageChat()})()}
        )(),
    )

    stream = await provider._stream_impl(messages=[])
    async for _ in stream:
        pass

    assert stream.usage is not None
    assert stream.usage.input_tokens == 2_000
    assert stream.usage.cache_read_tokens == 2_000
    assert stream.usage.cache_write_tokens == 6_000
    assert (
        stream.usage.input_tokens
        + stream.usage.cache_read_tokens
        + stream.usage.cache_write_tokens
        == 10_000
    )
