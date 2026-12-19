# Model Discovery

Status: **implemented.** Kon has no built-in provider catalog and no
provider names. Models come from the configured OpenAI-compatible
endpoint's `GET {base_url}/models` listing, discovered synchronously
at startup.

## Goal

Autodiscover models from an OpenAI-compatible endpoint instead of
relying on a hand-maintained catalog. Arbitrary model IDs work via
`--model` regardless, but discovery makes them visible in the `/model`
picker and supplies `max_tokens` / `context_window` / vision /
thinking metadata instead of the `DEFAULT_MAX_TOKENS` (16384) fallback.

## Design

1. **`src/kon/llm/discovery.py`** — synchronous `httpx.Client`
   `GET {base_url}/models`, plus a pure `parse_models_payload()` that is
   unit-testable from fixtures. No `openai` import at module level
   (preserves `tests/test_llm_lazy_imports.py`). All HTTP/auth/parse
   failures degrade to `[]` — startup is never blocked.
2. **Runtime-local registry** — `ConversationRuntime._discovered:
   dict[str, Model]` keyed by model ID, populated once in the sync
   `initialize()` from the effective base URL (explicit `--base-url` →
   `[llm] default_base_url` → `KON_BASE_URL` → the OpenAI SDK default
   (`https://api.openai.com/v1`), used for discovery only). `list_models()`
   returns only discovered models; `ui.hidden_models` filters the
   picker by plain model ID.
3. **Lookups consult the registry** — `_provider_config`,
   `switch_model` (reuse path), and `prepare_for_run` use discovered
   `max_tokens`/`context_window` when present. There is no catalog
   fallback; undiscovered models get `DEFAULT_MAX_TOKENS` and
   `DEFAULT_CONTEXT_WINDOW` (128k).
4. **One provider** — `OpenAICompletionsProvider` (Chat Completions)
   only. The endpoint is identified by `base_url` + `model`, the key
   by `OPENAI_API_KEY` / `--api-key`, and auth behaviour by the single
   `[llm.auth] mode` (`auto` / `required` / `none`). The `developer`
   role is used only for `api.openai.com` or when no base URL is set.
   Thinking format, `store`, and reasoning-effort mapping are keyed by
   host/model in `_detect_compat` (DeepSeek, Z.AI, local Gemma), not by
   provider names.

### Why sync

`initialize()` is already sync (`src/kon/ui/app.py` `on_mount`,
headless), so sync discovery needs no async plumbing and the active
model's metadata is correct from the first run. Discovery uses a
dedicated short timeout, never `llm.request_timeout_seconds`.

## API

```python
def discover_models(*, base_url: str, api_key: str | None, auth_mode: AuthMode, verify: bool | None = None) -> list[Model]: ...
def parse_models_payload(payload: dict, *, base_url: str) -> list[Model]: ...
```

Key resolution uses `resolve_api_key(..., env_vars=("OPENAI_API_KEY",),
auth_mode=...)`: local endpoints + `auto` use the `kon-local`
placeholder; remote endpoints without a key return `[]` without
making a request. Discovery sends the key to the user-supplied base
URL only.

## Parsing rules and traps

| Kon field | Source (first present wins) |
|---|---|
| `id` | payload `id` |
| `base_url` | caller-supplied (never parsed) |
| `max_tokens` | `max_output_tokens` → `DEFAULT_MAX_TOKENS` |
| `context_window` | top-level or nested (`meta`/`architecture`/`capabilities`/`limits`/`metadata`/`parameters`) `context_window` / `context_length` / `max_context_length` / `max_model_len` / `context_size` / `max_context` / `n_ctx` / `ctx_size` → `DEFAULT_CONTEXT_WINDOW` (128k) |
| `supports_images` | top-level `input_modalities` (list) → `architecture.input_modalities` (list) → `capabilities.vision` → `False` |
| `supports_thinking` | `effort` / `reasoning` level lists (`supported_levels` / `supported_efforts` / `levels`) → `capabilities.thinking` (`True`, level list, or `{supported: true}`) → `False` |

- **URL joining:** versioned last segments (`v1`, `v4`, `v1beta`, …)
  take `/models` directly; a bare host takes `/v1/models`. Any other
  path (`…/paas`, `…/api`) is ambiguous, so candidates are tried in
  order — `{base}/models`, then `{base}/v1/models` — and the first
  that answers wins. Never double-prefix.
- **Filter only positively non-text** models (`output_modalities`
  present and lacking `"text"`). Keep unknown-shape entries with
  defaults so manual `--model` behaviour is preserved. Do not parse
  `function_calling`, `supported_parameters`, `status`, or
  `meta.llamaswap.*` (except as a context fallback).
- **Efforts trap:** `capabilities.effort` omits `minimal`/`none` for
  some models while `reasoning.supported_efforts` includes them —
  parse from `reasoning`, not `capabilities.effort`.
- **Context trap:** prefer top-level fields first; some servers return
  `meta.n_ctx: null` everywhere.
- **Staleness:** the list is fetched once at startup and goes stale
  until restart. Listing unloaded models is fine (llama-swap loads on
  demand).

## Evidence — live probes (2026-12-19)

### DeepSeek — `https://api.deepseek.com/v1/models` (2 models)

| ID | `context_window` | `max_output_tokens` | `input_modalities` | `effort.supported_levels` |
|---|---|---|---|---|
| `deepseek-flash` | 1,048,576 | 393,216 | text, image | low, high, max (default high) |
| `deepseek-v4-pro` | 1,048,576 | 393,216 | text | low, high, max (default high) |

### llamaswap — `http://localhost:8000/v1/models` (12 models)

Rich, non-standard dialect: `architecture`
(`input_modalities`/`output_modalities`), `capabilities`
(`vision`, `function_calling`, `thinking`, `effort`), `context_length`
and `context_window` (always equal when present), `reasoning`
(`supported_efforts`), `status`, `supported_parameters`,
`meta.llamaswap`. No model reports `max_output_tokens`.

| Category | Models |
|---|---|
| Chat, tools + thinking | `halogen-flash` (262,144), `muse-glimmer-1.5-30b-xtx-vulkan` (262,144), `qwen4-35b-a3b-ISTA-q4-xtx-vulkan` (262,144), `qwen4-35b-a3b-xtx-vulkan` (151,552) |
| Chat, tools, no thinking | `inkling2-mini-xtx-nib-dflash2` (263,680), `swift-inkling2-mini-nib` (524,288) |
| Chat, vision only | `qwen38-27b-hipfire-mq4-xts` (126,976), `qwen4-35b-a3b-xtx-amd-engine` (262,144) |
| Non-chat / unknown | `ace-music-xtx-vulkan`, `yue2-xtx-vulkan` (text→audio), `comfyui_auto`, `qwen4-35b-a3b-unbound-xtx-vulkan` |

Conclusions: providers give **partial, provider-specific metadata,
not a full specification** — context size is reported reliably (when
present); vision/thinking are inferable; max-output is often missing.
Runtime behaviour (thinking format, `developer` role, auth) is not in
`/models` and stays in the provider.

## Out of scope

- Async background refresh and refresh-on-`/model`.
- Per-model overrides / allowlist config.
- Per-model thinking-level maps driven by discovered effort lists.
- Model loading/unloading, health/`/props` probing, cost metadata.
