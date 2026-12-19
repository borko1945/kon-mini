from kon.llm.discovery import discover_models, parse_models_payload
from kon.llm.models import DEFAULT_MAX_TOKENS


def _parse(data, **kwargs):
    defaults = {"base_url": "http://localhost:8000/v1"}
    return parse_models_payload({"data": data}, **{**defaults, **kwargs})


def test_payload_uses_reported_max_output_and_context():
    models = _parse(
        [
            {
                "id": "flash",
                "context_window": 1048576,
                "max_output_tokens": 393216,
                "input_modalities": ["text", "image"],
                "effort": {"supported_levels": ["low", "high", "max"], "default": "high"},
            },
            {
                "id": "pro",
                "context_window": 1048576,
                "max_output_tokens": 393216,
                "input_modalities": ["text"],
                "effort": {"supported_levels": ["low", "high", "max"]},
            },
        ],
        base_url="https://api.example.com",
    )

    assert [
        (m.id, m.max_tokens, m.context_window, m.supports_images, m.supports_thinking)
        for m in models
    ] == [("flash", 393216, 1048576, True, True), ("pro", 393216, 1048576, False, True)]
    assert all(m.base_url == "https://api.example.com" for m in models)


def test_llamaswap_payload_vision_thinking_and_context_fallbacks():
    models = _parse(
        [
            {
                "id": "halogen-flash",
                "context_length": 262144,
                "architecture": {"input_modalities": ["text"]},
                "capabilities": {"vision": False, "effort": {"supported_levels": ["low", "high"]}},
                "reasoning": {"supported_efforts": ["minimal", "none", "low", "high"]},
            },
            {
                "id": "qwen-vision",
                "context_window": 262144,
                "architecture": {"input_modalities": ["text", "image"]},
                "capabilities": {"vision": True},
            },
            {"id": "meta-ctx", "meta": {"n_ctx": 32768}},
            {"id": "plain"},
        ]
    )
    by_id = {m.id: m for m in models}

    assert by_id["halogen-flash"].supports_thinking is True
    assert by_id["halogen-flash"].context_window == 262144
    assert by_id["halogen-flash"].max_tokens == DEFAULT_MAX_TOKENS
    assert by_id["qwen-vision"].supports_images is True
    assert by_id["meta-ctx"].context_window == 32768
    plain = by_id["plain"]
    assert (plain.context_window, plain.supports_images, plain.supports_thinking) == (
        128_000,
        False,
        False,
    )
    assert plain.max_tokens == DEFAULT_MAX_TOKENS


def test_top_level_input_modalities_win_over_capabilities():
    models = _parse([{"id": "x", "input_modalities": ["text"], "capabilities": {"vision": True}}])
    assert models[0].supports_images is False


def test_non_text_models_filtered_but_unknown_shapes_kept():
    models = _parse(
        [
            {"id": "audio", "output_modalities": ["audio"]},
            {"id": "arch-audio", "architecture": {"output_modalities": ["audio"]}},
            {"id": "chat", "output_modalities": ["text"]},
            {"id": "unknown"},
            {"id": ""},
            "not-a-dict",
        ]
    )
    assert [m.id for m in models] == ["chat", "unknown"]


def test_malformed_payloads_are_empty():
    assert parse_models_payload({}, base_url="http://x/v1") == []
    assert parse_models_payload({"data": "nope"}, base_url="http://x/v1") == []


class _Response:
    def __init__(self, status=200, payload=None, error=None):
        self._status, self._payload, self._error = status, payload, error

    def raise_for_status(self):
        if self._status >= 400:
            raise RuntimeError("HTTP error")

    def json(self):
        if self._error:
            raise self._error
        return self._payload


class _FakeClient:
    def __init__(self, response):
        self.response, self.requests = response, []

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def get(self, url, headers=None):
        self.requests.append((url, headers))
        return self.response


def _discover(monkeypatch, response, **kwargs):
    client = _FakeClient(response)
    monkeypatch.setattr("kon.llm.discovery.httpx.Client", lambda **_: client)
    defaults = {"base_url": "http://localhost:8000/v1", "api_key": "test-key", "auth_mode": "auto"}
    return discover_models(**{**defaults, **kwargs}), client


def test_discover_models_joins_versioned_and_bare_base_urls(monkeypatch):
    models, client = _discover(monkeypatch, _Response(payload={"data": [{"id": "m1"}]}))
    assert [m.id for m in models] == ["m1"]
    assert client.requests[0][0] == "http://localhost:8000/v1/models"
    assert client.requests[0][1] == {"Authorization": "Bearer test-key"}

    _, client = _discover(
        monkeypatch, _Response(payload={"data": []}), base_url="https://api.example.com"
    )
    assert client.requests[0][0] == "https://api.example.com/v1/models"

    _, client = _discover(
        monkeypatch, _Response(payload={"data": []}), base_url="https://api.example.com/paas/v4/"
    )
    assert client.requests[0][0] == "https://api.example.com/paas/v4/models"


def test_discover_models_http_and_parse_failures_return_empty(monkeypatch):
    assert _discover(monkeypatch, _Response(status=401))[0] == []
    assert _discover(monkeypatch, _Response(error=ValueError("bad json")))[0] == []
    assert _discover(monkeypatch, _Response(payload=["not-a-dict"]))[0] == []


def test_discover_models_remote_without_key_makes_no_request(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    models, client = _discover(
        monkeypatch,
        _Response(payload={"data": [{"id": "m1"}]}),
        base_url="https://api.openai.com/v1",
        api_key=None,
        auth_mode="required",
    )
    assert models == []
    assert client.requests == []


def test_discover_models_local_auto_uses_placeholder(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    models, client = _discover(
        monkeypatch, _Response(payload={"data": [{"id": "m1"}]}), api_key=None, auth_mode="auto"
    )
    assert [m.id for m in models] == ["m1"]
    assert client.requests[0][1] == {"Authorization": "Bearer kon-local"}


def test_discover_models_no_base_url(monkeypatch):
    assert discover_models(base_url="", api_key="k", auth_mode="auto") == []


def test_non_list_input_modalities_fall_through_to_capabilities():
    models = _parse([{"id": "x", "input_modalities": "text", "capabilities": {"vision": True}}])
    assert models[0].supports_images is True


def test_top_level_text_does_not_mask_non_text_architecture():
    models = _parse(
        [
            {
                "id": "audio",
                "output_modalities": ["text"],
                "architecture": {"output_modalities": ["audio"]},
            },
            {"id": "chat", "output_modalities": ["text"]},
        ]
    )
    assert [m.id for m in models] == ["chat"]


def test_zero_max_output_tokens_falls_back_to_default():
    models = _parse([{"id": "x", "max_output_tokens": 0}])
    assert models[0].max_tokens == DEFAULT_MAX_TOKENS


class _RoutingClient:
    """Answers only the configured URL; every other URL 404s."""

    def __init__(self, ok_url: str, payload: dict):
        self.ok_url, self.payload, self.requests = ok_url, payload, []

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def get(self, url, headers=None):
        self.requests.append(url)
        if url == self.ok_url:
            return _Response(payload=self.payload)
        return _Response(status=404)


def test_discover_models_falls_back_for_ambiguous_path(monkeypatch):
    client = _RoutingClient("https://api.example.com/paas/v1/models", {"data": [{"id": "m1"}]})
    monkeypatch.setattr("kon.llm.discovery.httpx.Client", lambda **_: client)
    models = discover_models(
        base_url="https://api.example.com/paas", api_key="k", auth_mode="auto"
    )
    assert [m.id for m in models] == ["m1"]
    assert client.requests == [
        "https://api.example.com/paas/models",
        "https://api.example.com/paas/v1/models",
    ]


def test_discover_models_version_like_suffix_uses_models_directly(monkeypatch):
    _, client = _discover(
        monkeypatch, _Response(payload={"data": []}), base_url="https://api.example.com/v1beta"
    )
    assert client.requests[0][0] == "https://api.example.com/v1beta/models"
