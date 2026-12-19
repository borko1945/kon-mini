from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from . import config as kon_config
from .context import Context
from .core.compaction import generate_summary, summary_max_tokens
from .core.handoff import generate_handoff_prompt
from .core.types import AssistantMessage, TextContent, UserMessage
from .llm import BaseProvider, Model, ProviderConfig
from .llm.models import DEFAULT_MAX_TOKENS
from .loop import Agent, build_system_prompt
from .providers import ModelRef, Registry, failed_warnings, persist_last_used, select_initial
from .session import CustomMessageEntry, MessageEntry, Session
from .tools import BaseTool, get_tool_definitions, get_tools


def create_provider(config: ProviderConfig) -> BaseProvider:
    # Imported lazily so importing the runtime does not pull in the
    # OpenAI SDK (see tests/test_llm_lazy_imports.py).
    from .llm.providers.openai_completions import OpenAICompletionsProvider

    return OpenAICompletionsProvider(config)


@dataclass
class RuntimeInitResult:
    provider_error: str | None = None
    warnings: list[str] = field(default_factory=list)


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


class ConversationRuntime:
    def __init__(self, *, cwd: str, thinking_level: str, tools: list[BaseTool]) -> None:
        self.cwd = cwd
        self.model: str | None = None  # "provider/model"
        self.thinking_level = thinking_level
        self._default_tools = list(tools)
        self.tools = list(tools)
        self.provider: BaseProvider | None = None
        self.session: Session | None = None
        self.agent: Agent | None = None
        self.context: Context | None = None
        self._registry: Registry | None = None

    def resolve_system_prompt(
        self, session: Session | None = None, context: Context | None = None
    ) -> str:
        return (session.system_prompt if session else None) or build_system_prompt(
            self.cwd, context=context, tools=self.tools
        )

    def _restore_session_tools(self, session: Session | None) -> None:
        if session and session.tools is not None:
            self.tools = get_tools(session.tools)
        else:
            self.tools = list(self._default_tools)

    def _lookup_model(self, key: str | None) -> Model | None:
        ref = ModelRef.parse(key)
        return self._registry.lookup(ref) if ref and self._registry else None

    def context_window_for(self, key: str | None) -> int | None:
        model_info = self._lookup_model(key)
        return model_info.context_window if model_info else None

    def _max_tokens_for(self, key: str | None) -> int:
        model_info = self._lookup_model(key)
        return model_info.max_tokens if model_info else DEFAULT_MAX_TOKENS

    def list_models(self) -> list[Model]:
        return list(self._registry.models) if self._registry else []

    def _provider_config(
        self, *, ref: ModelRef, thinking_level: str | None = None, session_id: str | None = None
    ) -> ProviderConfig | None:
        if self._registry is None:
            return None
        return self._registry.provider_config(
            ref, thinking_level=thinking_level or self.thinking_level, session_id=session_id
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
        session_ref: ModelRef | None = None
        thinking_level = self.thinking_level

        if resume_session:
            session = Session.continue_by_id(self.cwd, resume_session)
            if session.entries:
                model_info = session.model
                if model_info and model_info[0]:
                    session_ref = ModelRef(provider=model_info[0], model=model_info[1])
                thinking_level = session.thinking_level
        elif continue_recent:
            session = Session.continue_recent(
                self.cwd,
                thinking_level=thinking_level,
                system_prompt=self.resolve_system_prompt(None, context=context),
            )
            if session.entries:
                model_info = session.model
                if model_info and model_info[0]:
                    session_ref = ModelRef(provider=model_info[0], model=model_info[1])
                thinking_level = session.thinking_level

        self._restore_session_tools(session)
        model, registry, persisted_thinking = select_initial(self.cwd, session_ref)
        self._registry = registry
        # A resumed/continued session keeps its own thinking level.
        if persisted_thinking and not (session and session.entries):
            thinking_level = persisted_thinking
        warnings = failed_warnings(registry)

        provider: BaseProvider | None = None
        provider_error: str | None = None
        if model is None:
            provider_error = "No model available: no providers configured or no models discovered"
        else:
            provider_config = registry.provider_config(
                ModelRef(provider=model.provider, model=model.id),
                thinking_level=thinking_level,
                session_id=session.id if session else None,
            )
            if provider_config is None:
                provider_error = f"Provider {model.provider} is not configured"
            else:
                try:
                    provider = create_provider(provider_config)
                except ValueError as e:
                    provider_error = str(e)

        if provider:
            valid_levels = provider.thinking_levels
            if thinking_level not in valid_levels:
                thinking_level = valid_levels[0] if valid_levels else "high"
                provider.set_thinking_level(thinking_level)
        if session and session.thinking_level != thinking_level:
            session.set_thinking_level(thinking_level)

        if not continue_recent and not resume_session:
            session = Session.create(
                self.cwd,
                model_id=model.id if model else None,
                provider=model.provider if model else None,
                base_url=provider.config.base_url
                if provider
                else (model.base_url if model else None),
                thinking_level=thinking_level,
                system_prompt=self.resolve_system_prompt(None, context=context),
                tools=[t.name for t in self.tools],
            )
            if model is not None:
                session.append_model_change(
                    model.id,
                    model.provider,
                    provider.config.base_url if provider else model.base_url,
                )

        self.model = model.key if model else None
        self.thinking_level = thinking_level
        self.provider = provider
        self.session = session
        self.agent = self._new_agent(provider, session, context) if provider and session else None
        self._sync_provider_session_id()
        # Persist even when provider creation failed, so the next
        # session (e.g. in a new directory) still starts on this model.
        self._persist_last_used(model)

        return RuntimeInitResult(provider_error=provider_error, warnings=warnings)

    def _persist_last_used(self, model: Model | None = None) -> None:
        if model is None and self._registry and (ref := ModelRef.parse(self.model)):
            model = self._registry.resolve(ref)
        persist_last_used(model, self.thinking_level)

    def _sync_provider_session_id(self) -> None:
        if self.provider and self.session:
            self.provider.config.session_id = self.session.id

    def create_session(self) -> Session:
        ref = ModelRef.parse(self.model)
        model = self._registry.resolve(ref) if ref and self._registry else None
        session = Session.create(
            self.cwd,
            model_id=model.id if model else None,
            provider=model.provider if model else None,
            base_url=model.base_url if model else None,
            thinking_level=self.thinking_level,
            system_prompt=self.resolve_system_prompt(context=self.context),
            tools=[t.name for t in self.tools],
        )
        if model:
            session.append_model_change(model.id, model.provider, model.base_url)
        return session

    def new_session(self, *, reload_context: bool = False) -> Session:
        self._restore_session_tools(None)
        if reload_context:
            self.context = Context.load(self.cwd)
        session = self.create_session()
        self.session = session
        if session.model:
            self.model = (
                session.model[0] + "/" + session.model[1] if session.model[0] else session.model[1]
            )
        self._sync_provider_session_id()
        if self.provider is not None:
            self.agent = self._new_agent(self.provider, session, self.context)
        return session

    def switch_model(self, model: Model) -> None:
        ref = ModelRef(provider=model.provider, model=model.id)
        provider_config = self._provider_config(
            ref=ref, session_id=self.session.id if self.session else None
        )
        if provider_config is None:
            raise ValueError(f"Provider {model.provider} is not configured")
        if (
            self.provider is None
            or self.provider.config.base_url != provider_config.base_url
            or self.provider.config.api_key != provider_config.api_key
        ):
            self.provider = create_provider(provider_config)
            self.provider.config.max_tokens = model.max_tokens
        else:
            self.provider.config.model = model.id
            self.provider.config.base_url = provider_config.base_url
            self.provider.config.api_key = provider_config.api_key
            self.provider.config.max_tokens = model.max_tokens

        self.model = model.key

        if self.session:
            self.session.set_model(model.id, model.provider, provider_config.base_url)
        if self.agent and self.provider:
            self.agent.provider = self.provider
            self.agent.config.context_window = model.context_window
            self.agent.config.max_output_tokens = model.max_tokens
        self._persist_last_used(model)

    def set_thinking_level(self, level: str) -> None:
        if self.provider is None:
            return
        self.provider.set_thinking_level(level)
        self.thinking_level = level
        if self.session:
            self.session.set_thinking_level(level)
        self._persist_last_used()

    def load_session(self, session_path: str | Path) -> Session:
        session = Session.load(session_path)
        model = self.model
        provider = self.provider
        thinking_level = session.thinking_level

        model_info = session.model
        restored = False
        if model_info and model_info[0]:
            ref = ModelRef(provider=model_info[0], model=model_info[1])
            provider_config = self._provider_config(
                ref=ref, thinking_level=thinking_level, session_id=session.id
            )
            if provider_config is not None:
                if (
                    provider is None
                    or provider.config.base_url != provider_config.base_url
                    or provider.config.api_key != provider_config.api_key
                ):
                    provider = create_provider(provider_config)
                model = ref.key
                restored = True

        if provider:
            valid_levels = provider.thinking_levels
            if valid_levels and thinking_level not in valid_levels:
                thinking_level = valid_levels[0]

        self.session = session
        self.model = model
        self.thinking_level = thinking_level
        self.provider = provider
        self._restore_session_tools(session)

        if restored and self.provider and model_info:
            self.provider.config.model = model_info[1]
            if (discovered := self._lookup_model(model)) is not None:
                self.provider.config.max_tokens = discovered.max_tokens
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
            self.session.messages,
            self.provider,
            system_prompt=self.agent.system_prompt,
            max_tokens=summary_max_tokens(
                self.agent.config.context_window
                or self.context_window_for(self.model)
                or kon_config.agent.default_context_window,
                tokens_before,
                self.provider.config.max_tokens,
            ),
            tools=get_tool_definitions(self.tools),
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
            source_session.messages,
            self.provider,
            system_prompt=self.agent.system_prompt,
            query=query,
            tools=get_tool_definitions(self.tools),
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
        if self.provider is not None:
            self.agent = self._new_agent(self.provider, new_session, self.context)

        return HandoffResult(prompt=prompt, source_session=source_session, new_session=new_session)
