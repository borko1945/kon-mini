from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from . import config as kon_config
from .config import set_last_used_model
from .context import Context
from .core.compaction import generate_summary, summary_max_tokens
from .core.handoff import generate_handoff_prompt
from .core.types import AssistantMessage, TextContent, UserMessage
from .llm import BaseProvider, Model, ProviderConfig
from .llm.base import AuthMode
from .llm.discovery import discover_models
from .llm.models import DEFAULT_MAX_TOKENS
from .loop import Agent, build_system_prompt
from .session import CustomMessageEntry, MessageEntry, Session
from .tools import BaseTool


def create_provider(config: ProviderConfig) -> BaseProvider:
    # Imported lazily so importing the runtime does not pull in the
    # OpenAI SDK (see tests/test_llm_lazy_imports.py).
    from .llm.providers.openai_completions import OpenAICompletionsProvider

    return OpenAICompletionsProvider(config)


def default_base_url() -> str | None:
    return os.environ.get("KON_BASE_URL") or None


@dataclass
class RuntimeInitResult:
    provider_error: str | None = None


@dataclass
class CompactionResult:
    tokens_before: int


@dataclass
class HandoffResult:
    prompt: str
    source_session: Session
    new_session: Session


@dataclass
class TreeNavigationResult:
    editor_text: str | None = None


def _same_base_url(left: str | None, right: str | None) -> bool:
    return (left or "").rstrip("/") == (right or "").rstrip("/")


@dataclass
class InitialModelSelection:
    model: str | None
    base_url: str | None
    discovered: dict[str, Model]
    # Whether starting on this model should become the global last-used
    # model. Fallbacks never overwrite a stored global model that was
    # merely undiscoverable this run.
    persist: bool


@dataclass
class _InitialModelContext:
    explicit_model: str | None
    session_model: str | None
    base_url: str | None
    discovered: dict[str, Model]
    configured: str
    stored_base_url: str
    explicit_base_url: str | None


class InitialModelSelector:
    """Pick the initial model for a session, trying strategies in order."""

    def __init__(
        self,
        *,
        cwd: str,
        explicit_model: str | None,
        explicit_base_url: str | None,
        api_key: str | None,
        auth_mode: AuthMode,
        fallback_base_url: str | None,
    ) -> None:
        self.cwd = cwd
        self.explicit_model = explicit_model
        self.explicit_base_url = explicit_base_url
        self.api_key = api_key
        self.auth_mode: AuthMode = auth_mode
        self.fallback_base_url = fallback_base_url

    def select(
        self, *, session_model: str | None, session_base_url: str | None
    ) -> InitialModelSelection:
        base_url = self.explicit_base_url or session_base_url or self.fallback_base_url
        ctx = _InitialModelContext(
            explicit_model=self.explicit_model,
            session_model=session_model,
            base_url=base_url,
            discovered=self._discover(base_url),
            configured=kon_config.llm.last_used_model,
            stored_base_url=getattr(kon_config.llm, "last_used_base_url", ""),
            explicit_base_url=self.explicit_base_url,
        )
        for strategy in (
            self._from_explicit,
            self._from_session,
            self._from_global,
            self._from_local_session,
            self._from_first_discovered,
        ):
            if (selection := strategy(ctx)) is not None:
                return selection
        return InitialModelSelection(None, base_url, ctx.discovered, False)

    def _discover(self, base_url: str | None) -> dict[str, Model]:
        if not base_url:
            return {}
        return {
            m.id: m
            for m in discover_models(
                base_url=base_url, api_key=self.api_key, auth_mode=self.auth_mode
            )
        }

    def _from_explicit(self, ctx: _InitialModelContext) -> InitialModelSelection | None:
        if ctx.explicit_model:
            return InitialModelSelection(ctx.explicit_model, ctx.base_url, ctx.discovered, True)
        return None

    def _from_session(self, ctx: _InitialModelContext) -> InitialModelSelection | None:
        if ctx.session_model:
            return InitialModelSelection(ctx.session_model, ctx.base_url, ctx.discovered, True)
        return None

    def _from_global(self, ctx: _InitialModelContext) -> InitialModelSelection | None:
        if not ctx.configured:
            return None
        if ctx.configured in ctx.discovered:
            return InitialModelSelection(ctx.configured, ctx.base_url, ctx.discovered, True)
        # The last used model belongs to a different endpoint than the
        # resolved one (e.g. it was used via --base-url); rediscover from
        # its stored endpoint instead of falling back to another model.
        if (
            not ctx.explicit_base_url
            and ctx.stored_base_url
            and not _same_base_url(ctx.stored_base_url, ctx.base_url)
        ):
            stored_discovered = self._discover(ctx.stored_base_url)
            if ctx.configured in stored_discovered:
                ctx.discovered = stored_discovered
                ctx.base_url = ctx.stored_base_url
                return InitialModelSelection(ctx.configured, ctx.base_url, ctx.discovered, True)
        return None

    def _from_local_session(self, ctx: _InitialModelContext) -> InitialModelSelection | None:
        last = Session.last_used_model(self.cwd)
        if last and last[0] in ctx.discovered:
            return InitialModelSelection(
                last[0],
                ctx.explicit_base_url or last[1] or ctx.base_url,
                ctx.discovered,
                persist=not ctx.configured,
            )
        return None

    def _from_first_discovered(self, ctx: _InitialModelContext) -> InitialModelSelection | None:
        if ctx.discovered:
            return InitialModelSelection(
                next(iter(ctx.discovered)),
                ctx.base_url,
                ctx.discovered,
                persist=not ctx.configured,
            )
        return None


class ConversationRuntime:
    def __init__(
        self,
        *,
        cwd: str,
        model: str | None = None,
        api_key: str | None,
        base_url: str | None,
        thinking_level: str,
        tools: list[BaseTool],
        auth_mode: AuthMode = "auto",
    ) -> None:
        self.cwd = cwd
        self.model = model
        self.api_key = api_key
        # Keep the explicit CLI override separate from resolved model/session URLs.
        # It intentionally wins for every model selected during this runtime.
        self.explicit_base_url = base_url
        self.thinking_level = thinking_level
        self.tools = tools
        self.auth_mode: AuthMode = auth_mode

        self.provider: BaseProvider | None = None
        self.session: Session | None = None
        self.agent: Agent | None = None
        self.context: Context | None = None
        self._discovered: dict[str, Model] = {}

    def resolve_system_prompt(
        self, session: Session | None = None, context: Context | None = None
    ) -> str:
        return (session.system_prompt if session else None) or build_system_prompt(
            self.cwd, context=context, tools=self.tools
        )

    def _lookup_model(self, model_id: str) -> Model | None:
        return self._discovered.get(model_id)

    def _persist_last_used_model(self, model_id: str | None, base_url: str | None = None) -> None:
        if not model_id:
            return
        try:
            set_last_used_model(model_id, base_url)
        except Exception:
            pass

    def context_window_for(self, model_id: str) -> int | None:
        model_info = self._lookup_model(model_id)
        return model_info.context_window if model_info else None

    def _max_tokens_for(self, model_id: str) -> int:
        model_info = self._lookup_model(model_id)
        return model_info.max_tokens if model_info else DEFAULT_MAX_TOKENS

    def list_models(self) -> list[Model]:
        return list(self._discovered.values())

    def _resolved_base_url(self) -> str | None:
        return (
            self.explicit_base_url
            or (kon_config.llm.default_base_url or None)
            or default_base_url()
        )

    def _provider_config(
        self,
        *,
        model: str,
        base_url: str | None,
        thinking_level: str | None = None,
        session_id: str | None = None,
    ) -> ProviderConfig:
        return ProviderConfig(
            api_key=self.api_key,
            base_url=base_url,
            model=model,
            max_tokens=self._max_tokens_for(model),
            thinking_level=thinking_level or self.thinking_level,
            session_id=session_id,
            auth_mode=self.auth_mode,
        )

    def _new_agent(
        self, provider: BaseProvider, session: Session, context: Context | None = None
    ) -> Agent:
        context = context or Context.load(self.cwd)
        return Agent(
            provider=provider,
            tools=self.tools,
            session=session,
            cwd=self.cwd,
            context=context,
            system_prompt=self.resolve_system_prompt(session, context=context),
        )

    def initialize(
        self, *, resume_session: str | None = None, continue_recent: bool = False
    ) -> RuntimeInitResult:
        session: Session | None = None
        context = Context.load(self.cwd)
        self.context = context
        session_model: str | None = None
        session_base_url: str | None = None
        thinking_level = self.thinking_level

        if resume_session:
            session = Session.continue_by_id(self.cwd, resume_session)
            if session.entries:
                model_info = session.model
                if model_info:
                    session_model, session_base_url = model_info
                thinking_level = session.thinking_level
        elif continue_recent:
            session = Session.continue_recent(
                self.cwd,
                model_id=self.model,
                thinking_level=thinking_level,
                system_prompt=self.resolve_system_prompt(None, context=context),
            )
            if session.entries:
                model_info = session.model
                if model_info:
                    session_model, session_base_url = model_info
                thinking_level = session.thinking_level

        selection = InitialModelSelector(
            cwd=self.cwd,
            explicit_model=self.model,
            explicit_base_url=self.explicit_base_url,
            api_key=self.api_key,
            auth_mode=self.auth_mode,
            fallback_base_url=self._resolved_base_url(),
        ).select(session_model=session_model, session_base_url=session_base_url)
        model = selection.model
        effective_base_url = selection.base_url
        self._discovered = selection.discovered

        provider: BaseProvider | None = None
        provider_error: str | None = None
        if model is None:
            provider_error = "No model available: no --model given and no models discovered"
        else:
            provider_config = self._provider_config(
                model=model,
                base_url=effective_base_url,
                thinking_level=thinking_level,
                session_id=session.id if session else None,
            )
            try:
                provider = create_provider(provider_config)
            except ValueError as e:
                provider_error = str(e)

        if provider:
            valid_levels = provider.thinking_levels
            if thinking_level not in valid_levels:
                thinking_level = valid_levels[0] if valid_levels else "high"
                provider.set_thinking_level(thinking_level)

        if not continue_recent and not resume_session:
            session = Session.create(
                self.cwd,
                model_id=model,
                base_url=effective_base_url,
                thinking_level=thinking_level,
                system_prompt=self.resolve_system_prompt(None, context=context),
                tools=[t.name for t in self.tools],
            )
            if model is not None:
                session.append_model_change(model, effective_base_url)

        self.model = model
        self.thinking_level = thinking_level
        self.provider = provider
        self.session = session
        self.agent = self._new_agent(provider, session, context) if provider and session else None
        self._sync_provider_session_id()
        # Persist even when provider creation failed, so the next
        # session (e.g. in a new directory) still starts on this model.
        # Fallback selections do not overwrite a stored global last-used
        # model that was merely undiscoverable this run.
        if model and selection.persist:
            self._persist_last_used_model(model, effective_base_url)

        return RuntimeInitResult(provider_error=provider_error)

    def _sync_provider_session_id(self) -> None:
        if self.provider and self.session:
            self.provider.config.session_id = self.session.id

    def create_session(self) -> Session:
        if self.provider:
            model_base_url = self.provider.config.base_url
        elif (discovered := self._lookup_model(self.model)) is not None:
            model_base_url = discovered.base_url
        else:
            model_base_url = self._resolved_base_url()

        session = Session.create(
            self.cwd,
            model_id=self.model,
            thinking_level=self.thinking_level,
            system_prompt=self.resolve_system_prompt(),
            tools=[t.name for t in self.tools],
        )
        session.append_model_change(self.model, model_base_url)
        return session

    def new_session(self, *, reload_context: bool = False) -> Session:
        session = self.create_session()
        self.session = session
        if session.model:
            self.model, _ = session.model
        self._sync_provider_session_id()
        if self.agent is not None:
            self.agent.session = session
            if reload_context:
                self.agent.reload_context()
        elif self.provider is not None:
            self.agent = self._new_agent(self.provider, session)
        return session

    def switch_model(self, model: Model) -> None:
        target_base_url = (
            self.explicit_base_url
            or model.base_url
            or (self.provider.config.base_url if self.provider else None)
            or self._resolved_base_url()
        )

        if self.provider is None or not _same_base_url(
            self.provider.config.base_url, target_base_url
        ):
            provider_config = self._provider_config(
                model=model.id,
                base_url=target_base_url,
                session_id=self.session.id if self.session else None,
            )
            self.provider = create_provider(provider_config)
            # _provider_config only knows the discovered registry; the
            # switched-to model carries its own reported limit.
            self.provider.config.max_tokens = model.max_tokens
        else:
            self.provider.config.model = model.id
            self.provider.config.base_url = target_base_url
            self.provider.config.max_tokens = model.max_tokens

        self.model = model.id

        if self.session:
            self.session.set_model(model.id, target_base_url)
        if self.agent and self.provider:
            self.agent.provider = self.provider
        self._persist_last_used_model(model.id, target_base_url)

    def set_thinking_level(self, level: str) -> None:
        if self.provider is None:
            return
        self.provider.set_thinking_level(level)
        self.thinking_level = level
        if self.session:
            self.session.set_thinking_level(level)

    def load_session(self, session_path: str | Path) -> Session:
        session = Session.load(session_path)
        model = self.model
        provider = self.provider
        thinking_level = session.thinking_level

        model_info = session.model
        restored_base_url: str | None = None
        if model_info:
            model, session_base_url = model_info
            restored_base_url = (
                self.explicit_base_url
                or session_base_url
                or (provider.config.base_url if provider else None)
                or self._resolved_base_url()
            )
            if provider is None or not _same_base_url(provider.config.base_url, restored_base_url):
                provider_config = self._provider_config(
                    model=model,
                    base_url=restored_base_url,
                    thinking_level=thinking_level,
                    session_id=session.id,
                )
                provider = create_provider(provider_config)

        if provider:
            valid_levels = provider.thinking_levels
            if valid_levels and thinking_level not in valid_levels:
                thinking_level = valid_levels[0]

        # Commit only after all provider construction/validation above has succeeded.
        self.session = session
        self.model = model
        self.thinking_level = thinking_level
        self.provider = provider

        if model_info and self.provider:
            self.provider.config.model = model
            if restored_base_url:
                self.provider.config.base_url = restored_base_url
            self.provider.config.max_tokens = self._max_tokens_for(model)
            self.provider.config.session_id = session.id

        if self.provider:
            self.provider.set_thinking_level(thinking_level)
            self.agent = self._new_agent(self.provider, session)
        elif self.agent is not None:
            self.agent.session = session

        return session

    def navigate_tree(self, entry_id: str) -> TreeNavigationResult:
        if self.session is None:
            raise RuntimeError("Agent not initialized")
        entry = self.session.get_entry(entry_id)
        if entry is None:
            raise ValueError(f"Entry not found: {entry_id}")

        editor_text: str | None = None
        if isinstance(entry, MessageEntry) and isinstance(entry.message, UserMessage):
            self.session.move_to(entry.parent_id)
            content = entry.message.content
            if isinstance(content, str):
                editor_text = content
            else:
                editor_text = "".join(
                    part.text for part in content if isinstance(part, TextContent)
                )
        elif isinstance(entry, CustomMessageEntry):
            self.session.move_to(entry.parent_id)
            editor_text = entry.content
        else:
            self.session.move_to(entry_id)

        if self.agent is not None:
            self.agent.session = self.session
        self._sync_provider_session_id()
        return TreeNavigationResult(editor_text=editor_text)

    def prepare_for_run(self) -> Agent | None:
        if self.provider is None or self.session is None:
            return None
        if self.agent is None:
            self.agent = self._new_agent(self.provider, self.session)

        model_info = self._lookup_model(self.model)
        self.agent.provider = self.provider
        self.agent.session = self.session
        self.agent.tools = self.tools
        self.agent.config.context_window = model_info.context_window if model_info else None
        # Undiscovered models keep the provider's resolved limit (the
        # DEFAULT_MAX_TOKENS fallback) instead of dropping to None.
        self.agent.config.max_output_tokens = (
            model_info.max_tokens if model_info else self.provider.config.max_tokens
        )
        return self.agent

    def reload_context(self) -> None:
        if self.agent is not None:
            self.agent.reload_context()
            self.context = self.agent.context
        else:
            self.context = Context.load(self.cwd)

    def latest_assistant_usage_tokens(self) -> int:
        if self.session is None:
            return 0
        for entry in reversed(self.session.active_entries):
            if isinstance(entry, MessageEntry) and isinstance(entry.message, AssistantMessage):
                usage = entry.message.usage
                if usage is None:
                    continue
                return (
                    usage.input_tokens
                    + usage.output_tokens
                    + usage.cache_read_tokens
                    + usage.cache_write_tokens
                )
        return 0

    async def compact_now(self) -> CompactionResult:
        if self.provider is None or self.session is None or self.agent is None:
            raise RuntimeError("Agent not initialized")

        tokens_before = self.latest_assistant_usage_tokens()
        summary = await generate_summary(
            self.session.all_messages,
            self.provider,
            system_prompt=self.agent.system_prompt,
            max_tokens=summary_max_tokens(
                self.agent.config.context_window or kon_config.agent.default_context_window,
                tokens_before,
                self.provider.config.max_tokens,
            ),
        )
        self.session.append_compaction(
            summary=summary,
            first_kept_entry_id=self.session.leaf_id or "",
            tokens_before=tokens_before,
        )
        return CompactionResult(tokens_before=tokens_before)

    async def create_handoff(self, query: str) -> HandoffResult:
        if self.provider is None or self.session is None or self.agent is None:
            raise RuntimeError("Agent not initialized")

        source_session = self.session
        prompt = await generate_handoff_prompt(
            source_session.all_messages,
            self.provider,
            system_prompt=self.agent.system_prompt,
            query=query,
        )

        source_session_id = source_session.id
        new_session = self.create_session()
        new_session.append_custom_message(
            "handoff_backlink",
            f"Handoff from {source_session_id[:8]}",
            display=False,
            details={"target_session_id": source_session_id, "query": query},
        )
        source_session.append_custom_message(
            "handoff_forward_link",
            f"Handoff to {new_session.id[:8]}",
            display=False,
            details={"target_session_id": new_session.id, "query": query},
        )

        new_session.ensure_persisted()
        source_session.ensure_persisted()

        self.session = new_session
        self._sync_provider_session_id()
        if self.agent is not None:
            self.agent.session = new_session

        return HandoffResult(prompt=prompt, source_session=source_session, new_session=new_session)
