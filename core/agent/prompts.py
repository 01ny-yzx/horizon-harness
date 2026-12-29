"""Build and stabilize provider requests for the first turn and continuations."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from config.settings import settings
from core.agent.contracts import Guidance
from core.context_budget import (
    ContextBudgetDecision,
    apply_context_budget,
    context_budget_config_from_settings,
)
from core.memory import AgentTurnSessionContext
from core.memory_reference_guidance import (
    MemoryReferenceGuidance,
    resolve_memory_reference_guidance,
)
from core.message_validator import validate_openai_tool_messages
from core.prompt_pack import (
    PromptPack,
    build_initial_agent_turn_pack,
    build_tool_call_pack,
)
from core.request_guidance import (
    RequestGuidance,
    RequestGuidanceTransition,
    resolve_request_guidance,
    resolve_request_guidance_transition,
)
from core.session_compaction import is_context_overflow_failure
from core.state import TaskState
from prompts.base_prompt import build_runtime_model_identity_note
from providers.base import LLMCallOptions

if TYPE_CHECKING:
    from core.loop import AgentLoop


def _token_limit(value: Any) -> int | None:
    try:
        parsed = int(value) if value is not None else 0
    except (TypeError, ValueError):
        return None
    return parsed if parsed > 0 else None


def _model_context_tokens(llm: Any) -> int | None:
    return _token_limit(getattr(getattr(llm, "capabilities", None), "max_context_tokens", None))


def _model_input_tokens(llm: Any) -> int | None:
    return _token_limit(getattr(getattr(llm, "capabilities", None), "max_input_tokens", None))


def _model_output_tokens(llm: Any) -> int | None:
    return _token_limit(getattr(getattr(llm, "capabilities", None), "max_output_tokens", None))


def _reserved_output_tokens(llm: Any, options: Any) -> int | None:
    configured = getattr(options, "max_tokens", None)
    return _token_limit(configured if configured is not None else 1024)


def _session_epoch_guidance(
    context: AgentTurnSessionContext,
) -> tuple[RequestGuidance, RequestGuidanceTransition, MemoryReferenceGuidance]:
    """Expose content-free compatibility metadata; the epoch owns Session guidance."""

    paths = tuple(context.effective_instruction_paths)
    source_keys = set(context.system_context_source_keys)
    guidance = RequestGuidance(
        system_messages=(),
        instruction_paths=paths,
        unavailable_instruction_paths=(),
        root_instruction_included=bool(paths),
        root_instruction_fingerprint="",
        root_instruction_chars=0,
        persistent_guidance_included="horizon/persistent-instructions" in source_keys,
        persistent_guidance_fingerprint="",
        persistent_guidance_chars=0,
        persistent_load_success=True,
        effective_guidance_fingerprint="",
    )
    transition = RequestGuidanceTransition((), False, False)
    reference_available = "horizon/memory-reference-guidance" in source_keys
    references = MemoryReferenceGuidance((), reference_available, (), {}, True)
    return guidance, transition, references


@dataclass(frozen=True)
class TurnPrompt:
    pack: PromptPack
    guidance: Guidance
    summary: dict[str, Any]


@dataclass(frozen=True)
class PreparedRequest:
    context: AgentTurnSessionContext
    messages: list[dict[str, Any]]
    prompt: TurnPrompt
    options: LLMCallOptions
    budget: ContextBudgetDecision


def resolve_guidance(agent: AgentLoop, context: AgentTurnSessionContext | None, root: Path) -> Guidance:
    if agent._session_info is not None and context is not None:
        return Guidance(*_session_epoch_guidance(context))
    request = resolve_request_guidance(project_root=root, persistent_memory=agent.persistent_memory)
    transition = resolve_request_guidance_transition(
        request,
        previous_effective_fingerprint=agent._last_request_guidance_fingerprint,
    )
    references = resolve_memory_reference_guidance(persistent_memory=agent.persistent_memory)
    return Guidance(request, transition, references)


@dataclass(frozen=True)
class PromptBuilder:
    """Rebuild from the new session epoch after compaction without re-admitting user input."""

    agent: AgentLoop
    user_input: str
    tools: list[dict[str, Any]]
    access_mode: str
    options: LLMCallOptions
    task_state: TaskState | None = None

    @property
    def task_id(self) -> str:
        return self.task_state.task_id if self.task_state is not None else ""

    def build(
        self, context: AgentTurnSessionContext, guidance: Guidance, summary: dict[str, Any]
    ) -> TurnPrompt:
        args = dict(
            user_input=self.user_input,
            tools=self.tools,
            memory_messages=context.messages,
            system_context_messages=list(context.system_context_messages),
            request_guidance_messages=[
                *guidance.request.system_messages,
                *guidance.transition.system_messages,
            ],
            reference_guidance_messages=list(guidance.references.system_messages),
            runtime_model_identity_note=build_runtime_model_identity_note(
                self.agent.model_provider, self.agent.model_name
            ),
            current_user_included=True,
            agent_turn_context_summary=summary,
            access_mode=self.access_mode,
        )
        if self.task_state is None:
            pack = build_initial_agent_turn_pack(**args)
        else:
            pack = build_tool_call_pack(task_state=self.task_state, **args)
        return TurnPrompt(pack, guidance, summary)

    def rebuild(self, context: AgentTurnSessionContext) -> tuple[list[dict[str, Any]], TurnPrompt]:
        guidance = Guidance(*_session_epoch_guidance(context))
        summary = context.trace_summary()
        summary["runtime_model_identity_included"] = True
        if self.task_state is None:
            guidance.update_summary(summary)
        else:
            summary["agent_turn_context_mode"] = "normal"
        prompt = self.build(context, guidance, summary)
        return list(prompt.pack.messages), prompt

    def prepare(
        self, context: AgentTurnSessionContext, prompt: TurnPrompt, *, reuse: bool = False
    ) -> PreparedRequest:
        messages = list(prompt.pack.messages)
        stage = "initial_agent_turn" if self.task_state is None else "agent_continuation"
        if self.agent._session_info is not None:
            count = 0
            if not reuse:
                context, messages, prompt, count = self.agent._stabilize_session_provider_request(
                    context,
                    messages,
                    prompt,
                    task_id=self.task_id,
                    user_input=self.user_input,
                    tools=self.tools,
                    options=self.options,
                    rebuild=self.rebuild,
                )
            budget = self.agent._session_budget_decision(
                messages,
                self.tools,
                runtime_lane=stage,
                compacted=count > 0,
            )
        else:
            llm = self.agent.llm
            messages, budget = apply_context_budget(
                messages,
                tools=self.tools,
                runtime_lane=stage,
                task_state=self.task_state,
                config=context_budget_config_from_settings(settings),
                model_context_tokens=_model_context_tokens(llm),
                model_input_tokens=_model_input_tokens(llm),
                model_output_tokens=_model_output_tokens(llm),
                reserved_output_tokens=_reserved_output_tokens(llm, self.options),
            )
        return PreparedRequest(context, messages, prompt, self.options, budget)

    def recover_overflow(self, request: PreparedRequest, error: object) -> PreparedRequest | None:
        if self.agent._session_info is None or not is_context_overflow_failure(error):
            return None
        if not self.agent._compact_session_request_if_needed(
            request.context,
            request.messages,
            self.tools,
            self.options,
            overflow=True,
        ):
            return None
        context = self.agent._prepare_provider_session_context(self.task_id, self.user_input, promote=False)
        _, prompt = self.rebuild(context)
        prepared = self.prepare(context, prompt)
        validate_openai_tool_messages(prepared.messages)
        return prepared
