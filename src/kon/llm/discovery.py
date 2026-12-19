import re
from typing import Any

import httpx

from kon import config as kon_config

from .base import AuthMode, resolve_api_key
from .models import DEFAULT_CONTEXT_WINDOW, DEFAULT_MAX_TOKENS, Model

# A trailing segment that already pins the API version, e.g. "v1", "v4",
# "v1.2", "v1beta" -- the listing lives directly under it.
_VERSION_SEGMENT = re.compile(r"^v\d")


def _models_urls(base_url: str) -> list[str]:
    """Candidate ``/models`` URLs, most specific first.

    Versioned paths (``.../v1``, ``.../paas/v4``) take ``/models``
    directly. A bare host takes ``/v1/models``. Any other path
    (``.../paas``, ``.../api``) is ambiguous, so try ``/models`` under
    it before falling back to ``/v1/models``; the first URL that
    answers wins.
    """
    base_url = base_url.rstrip("/")
    last = base_url.rsplit("/", 1)[-1]
    if _VERSION_SEGMENT.match(last):
        return [f"{base_url}/models"]
    if "/" not in base_url.removeprefix("https://").removeprefix("http://"):
        return [f"{base_url}/v1/models"]
    return [f"{base_url}/models", f"{base_url}/v1/models"]


def _int(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float) and value.is_integer():
        return int(value)
    if isinstance(value, str):
        try:
            return int(value.strip())
        except ValueError:
            return None
    return None


def _dict(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _list(value: Any) -> list[Any]:
    return value if isinstance(value, list) else []


_CONTEXT_KEYS = (
    "context_window",
    "context_length",
    "max_context_length",
    "max_model_len",
    "context_size",
    "max_context",
    "n_ctx",
    "ctx_size",
)
_CONTEXT_SOURCES = (
    "meta",
    "architecture",
    "capabilities",
    "limits",
    "metadata",
    "parameters",
    "model_info",
    "info",
)


def _context_window(entry: dict[str, Any]) -> int | None:
    # OpenAI-compatible servers report context size under many names
    # (vLLM: max_model_len, Ollama/LM Studio: context_length, some
    # servers: nested meta/parameters), so probe all of them.
    for source in (entry, *(_dict(entry.get(name)) for name in _CONTEXT_SOURCES)):
        for key in _CONTEXT_KEYS:
            if (value := _int(source.get(key))) is not None:
                return value
    return None


def _supports_images(entry: dict[str, Any]) -> bool:
    # First source that reports modalities as a list wins; a missing or
    # malformed value falls through to the next source.
    for source in (entry, _dict(entry.get("architecture"))):
        modalities = source.get("input_modalities")
        if isinstance(modalities, list):
            return "image" in modalities
    capabilities = _dict(entry.get("capabilities"))
    if "vision" in capabilities:
        return bool(capabilities["vision"])
    return False


def _has_levels(value: Any) -> bool:
    # Accept level lists, a bare supported flag, or llama-swap style
    # per-level dicts such as {"low": {"supported": True}, "max": {"supported": False}}.
    if not isinstance(value, dict):
        return False
    if value.get("supported") is True:
        return True
    if (
        _list(value.get("supported_levels"))
        or _list(value.get("supported_efforts"))
        or _list(value.get("levels"))
    ):
        return True
    return any(_dict(v).get("supported") is True for v in value.values() if isinstance(v, dict))


def _supports_thinking(entry: dict[str, Any]) -> bool:
    capabilities = _dict(entry.get("capabilities"))
    if _has_levels(entry.get("effort")) or _has_levels(entry.get("reasoning")):
        return True
    if _has_levels(capabilities.get("effort")) or _has_levels(capabilities.get("reasoning")):
        return True
    if any(
        isinstance(opt, dict)
        and opt.get("type") in ("effort", "reasoning_effort")
        and _list(opt.get("values"))
        for opt in _list(entry.get("reasoning_options"))
    ):
        return True
    thinking = capabilities.get("thinking")
    return thinking is True or _has_levels(thinking)


def _is_non_text(entry: dict[str, Any]) -> bool:
    # Filter only when a source positively reports output modalities
    # without "text"; unknown shapes are kept.
    for source in (entry, _dict(entry.get("architecture"))):
        modalities = source.get("output_modalities")
        if isinstance(modalities, list) and "text" not in modalities:
            return True
    return False


def parse_models_payload(payload: dict[str, Any], *, base_url: str) -> list[Model]:
    models: list[Model] = []
    seen: set[str] = set()
    for entry in _list(payload.get("data")):
        if not isinstance(entry, dict):
            continue
        model_id = entry.get("id")
        if (
            not isinstance(model_id, str)
            or not model_id
            or model_id in seen
            or _is_non_text(entry)
        ):
            continue
        seen.add(model_id)
        context_window = _context_window(entry) or DEFAULT_CONTEXT_WINDOW
        reported_max = _int(entry.get("max_output_tokens"))
        models.append(
            Model(
                id=model_id,
                base_url=base_url,
                # A missing or zero reported limit falls back to the default.
                max_tokens=reported_max if reported_max else DEFAULT_MAX_TOKENS,
                supports_images=_supports_images(entry),
                supports_thinking=_supports_thinking(entry),
                context_window=context_window,
            )
        )
    return models


def discover_models(
    *, base_url: str, api_key: str | None, auth_mode: AuthMode, verify: bool | None = None
) -> list[Model]:
    if not base_url:
        return []
    key = resolve_api_key(api_key, base_url=base_url, auth_mode=auth_mode)
    if not key:
        return []
    if verify is None:
        verify = not kon_config.llm.tls.insecure_skip_verify
    # Startup must never be blocked by discovery: any transport, HTTP,
    # or parse failure on every candidate degrades to no models.
    for url in _models_urls(base_url):
        try:
            with httpx.Client(timeout=4.0, verify=verify) as client:
                response = client.get(url, headers={"Authorization": f"Bearer {key}"})
                response.raise_for_status()
                payload = response.json()
        except Exception:
            continue
        if isinstance(payload, dict):
            return parse_models_payload(payload, base_url=base_url)
        return []
    return []
