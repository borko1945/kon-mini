from kon.llm.discovery import parse_models_payload
from kon.llm.models import DEFAULT_CONTEXT_WINDOW


def _window(entry):
    return parse_models_payload({"data": [entry]}, base_url="http://x/v1")[0].context_window


def test_context_window_top_level_and_aliases():
    assert _window({"id": "a", "context_window": 262_144}) == 262_144
    assert _window({"id": "a", "context_length": 65_536}) == 65_536
    assert _window({"id": "a", "max_model_len": 32_000}) == 32_000  # vLLM
    assert _window({"id": "a", "max_context_length": 96_000}) == 96_000  # LM Studio
    assert _window({"id": "a", "context_length": "131072"}) == 131_072  # numeric string


def test_context_window_nested():
    assert _window({"id": "a", "meta": {"n_ctx": 16_384}}) == 16_384
    assert _window({"id": "a", "parameters": {"context_size": 24_576}}) == 24_576


def test_context_window_fallback_when_not_provided():
    assert DEFAULT_CONTEXT_WINDOW == 128_000
    assert _window({"id": "a"}) == 128_000
    assert _window({"id": "a", "context_window": 0}) == 128_000


def test_thinking_from_per_level_effort_dict():
    # llama-swap shape: no supported_* list, levels map to {supported: bool}
    entry = {
        "id": "a",
        "capabilities": {"effort": {"low": {"supported": True}, "max": {"supported": False}}},
    }
    assert (
        parse_models_payload({"data": [entry]}, base_url="http://x/v1")[0].supports_thinking
        is True
    )
    entry["capabilities"]["effort"] = {"max": {"supported": False}}
    assert (
        parse_models_payload({"data": [entry]}, base_url="http://x/v1")[0].supports_thinking
        is False
    )


def test_thinking_from_reasoning_options():
    entry = {"id": "a", "reasoning_options": [{"type": "effort", "values": ["low", "high"]}]}
    assert (
        parse_models_payload({"data": [entry]}, base_url="http://x/v1")[0].supports_thinking
        is True
    )
