"""Provider registry: the single place that knows about providers.

All provider logic lives here: discovering models from every configured
provider at startup, picking the initial model, building the runtime
provider config for a model, and persisting the last-used model.
A provider is just a name, a base URL, and an optional API key.
"""

import contextlib
from dataclasses import dataclass, field

from . import config as kon_config
from .config import Provider, clear_last_used_model, set_last_used_model
from .llm.base import ProviderConfig
from .llm.discovery import discover_models
from .llm.models import DEFAULT_MAX_TOKENS, Model
from .session import Session


@dataclass(frozen=True)
class ModelRef:
    provider: str
    model: str

    @property
    def key(self) -> str:
        return f"{self.provider}/{self.model}"

    @classmethod
    def parse(cls, text: str | None) -> "ModelRef | None":
        if not text or "/" not in text:
            return None
        provider, _, model = text.partition("/")
        if not provider or not model:
            return None
        return cls(provider=provider, model=model)


@dataclass
class Registry:
    providers: list[Provider] = field(default_factory=list)
    models: list[Model] = field(default_factory=list)  # config order, id-sorted per provider
    failed: list[str] = field(default_factory=list)  # provider names with no discovered models

    def provider(self, name: str) -> Provider | None:
        return next((p for p in self.providers if p.name == name), None)

    def lookup(self, ref: ModelRef) -> Model | None:
        return next(
            (m for m in self.models if m.provider == ref.provider and m.id == ref.model), None
        )

    def resolve(self, ref: ModelRef) -> Model | None:
        if (found := self.lookup(ref)) is not None:
            return found
        provider = self.provider(ref.provider)
        if provider is None:
            return None
        # Provider is configured but its model was not discovered (e.g.
        # it was down at startup): still use it, failing fast on chat.
        return Model(
            id=ref.model,
            provider=ref.provider,
            base_url=provider.base_url,
            max_tokens=DEFAULT_MAX_TOKENS,
            supports_images=False,
            supports_thinking=False,
        )

    def provider_config(
        self, ref: ModelRef, *, thinking_level: str, session_id: str | None = None
    ) -> ProviderConfig | None:
        provider = self.provider(ref.provider)
        if provider is None:
            return None
        found = self.lookup(ref)
        return ProviderConfig(
            api_key=provider.api_key or None,
            base_url=provider.base_url,
            model=ref.model,
            max_tokens=found.max_tokens if found else DEFAULT_MAX_TOKENS,
            thinking_level=thinking_level,
            session_id=session_id,
        )


def discover_all() -> Registry:
    providers: list[Provider] = []
    seen: set[str] = set()
    for provider in kon_config.llm.providers:
        if provider.name not in seen:
            seen.add(provider.name)
            providers.append(provider)
    models: list[Model] = []
    failed: list[str] = []
    for provider in providers:
        found = discover_models(
            base_url=provider.base_url, api_key=provider.api_key or None, provider=provider.name
        )
        if not found:
            failed.append(provider.name)
        else:
            models.extend(sorted(found, key=lambda m: m.id))
    return Registry(providers=providers, models=models, failed=failed)


def select_initial(
    cwd: str, session_ref: ModelRef | None
) -> tuple[Model | None, Registry, str | None]:
    """Pick the initial model and, when it is the stored last-used model,
    its persisted thinking level (None otherwise, e.g. for resumed
    sessions or fallbacks)."""
    registry = discover_all()
    cfg = kon_config.llm
    # A last-used provider that no longer exists in config clears the
    # stored last-used model entirely.
    if cfg.last_used_provider and registry.provider(cfg.last_used_provider) is None:
        clear_last_used_model()
    if session_ref and (model := registry.resolve(session_ref)) is not None:
        return model, registry, None
    if (
        cfg.last_used_provider
        and cfg.last_used_model
        and (model := registry.resolve(ModelRef(cfg.last_used_provider, cfg.last_used_model)))
        is not None
    ):
        return model, registry, cfg.last_used_thinking_level or None
    last = Session.last_used_model(cwd)
    if last and last[0] and (model := registry.lookup(ModelRef(last[0], last[1]))) is not None:
        return model, registry, None
    return (registry.models[0] if registry.models else None), registry, None


def persist_last_used(model: Model | None, thinking_level: str | None = None) -> None:
    if model and model.provider:
        with contextlib.suppress(Exception):
            set_last_used_model(model.id, model.provider, thinking_level=thinking_level)


def failed_warnings(registry: Registry) -> list[str]:
    return [f"Provider {name} did not respond during model discovery" for name in registry.failed]
