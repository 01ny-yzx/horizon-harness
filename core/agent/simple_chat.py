"""Run the tools-disabled chat path with the same session and memory lifecycle."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

from config.settings import settings
from core.agent.contracts import Guidance, RejectedTurn
from core.agent.prompts import (
    _model_context_tokens,
    _model_input_tokens,
    _model_output_tokens,
    _reserved_output_tokens,
    _session_epoch_guidance,
    resolve_guidance,
)
from core.agent.responses import finish_rejected_turn
from core.agent.tracing import _llm_profile_trace_fields
from core.context_budget import (
    apply_context_budget,
    context_budget_config_from_settings,
)
from core.finalization_path import (
    FinalAnswerPathDecision,
    record_final_answer_path_once,
)
from core.llm_call_profile import resolve_llm_call_options
from core.memory import AgentTurnSessionContext
from core.message_validator import message_tool_calls, validate_openai_tool_messages
from core.request_guidance import RequestGuidance, request_guidance_trace_payload
from core.runtime_metrics import RuntimeMetrics, elapsed_ms
from core.session_compaction import is_context_overflow_failure
from core.simple_fast_path import build_simple_chat_messages
from core.state import TaskState
from core.trace import AgentTrace
from prompts.base_prompt import build_runtime_model_identity_note
from providers.base import LLMCallOptions, extract_provider_metadata

if TYPE_CHECKING:
    from core.loop import AgentLoop


def _messages(
    agent: AgentLoop, user_input: str, session_context: AgentTurnSessionContext | None, guidance: Guidance
):
    request_guidance = guidance.request
    request_guidance_transition = guidance.transition
    reference_guidance = guidance.references
    return build_simple_chat_messages(
        agent.memory,
        user_input,
        history_messages=(session_context.messages if session_context is not None else None),
        current_user_included=session_context is not None,
        identity_note=build_runtime_model_identity_note(agent.model_provider, agent.model_name),
        system_context_messages=(
            list(session_context.system_context_messages) if session_context is not None else None
        ),
        request_guidance_messages=[
            *request_guidance.system_messages,
            *request_guidance_transition.system_messages,
        ],
        reference_guidance_messages=list(reference_guidance.system_messages),
    )


def _stabilize(
    agent: AgentLoop,
    user_input: str,
    task_state: TaskState,
    options: LLMCallOptions,
    context: AgentTurnSessionContext,
    messages: list[dict[str, Any]],
) -> tuple[AgentTurnSessionContext, list[dict[str, Any]], int]:
    def rebuild(current: AgentTurnSessionContext):
        return _messages(agent, user_input, current, Guidance(*_session_epoch_guidance(current))), None

    context, messages, _, count = agent._stabilize_session_provider_request(
        context,
        messages,
        None,
        task_id=task_state.task_id,
        user_input=user_input,
        tools=[],
        options=options,
        rebuild=rebuild,
    )
    return context, messages, count


def _complete(
    agent: AgentLoop,
    task_state: TaskState,
    user_input: str,
    metrics: RuntimeMetrics,
    session_context: AgentTurnSessionContext | None,
    messages: list[dict[str, Any]],
    final_answer_options: LLMCallOptions,
    request_guidance: RequestGuidance,
) -> tuple[Any, list[dict[str, Any]], float]:
    llm_started = time.perf_counter()
    try:
        assistant_message = agent.llm.chat(
            messages=messages,
            tools=[],
            options=final_answer_options,
        )
        if agent._session_info is None:
            agent._last_request_guidance_fingerprint = request_guidance.effective_guidance_fingerprint
    except Exception as exc:
        if (
            session_context is not None
            and is_context_overflow_failure(exc)
            and agent._compact_session_request_if_needed(
                session_context,
                messages,
                [],
                final_answer_options,
                overflow=True,
            )
        ):
            session_context = agent._prepare_provider_session_context(
                task_state.task_id, user_input, promote=False
            )

            guidance = Guidance(*_session_epoch_guidance(session_context))
            messages = _messages(agent, user_input, session_context, guidance)
            _, messages, _ = _stabilize(
                agent, user_input, task_state, final_answer_options, session_context, messages
            )
            validate_openai_tool_messages(messages)
            assistant_message = agent.llm.chat(
                messages=messages,
                tools=[],
                options=final_answer_options,
            )

        else:
            metrics.record_llm_call(
                messages=messages,
                tools=[],
                elapsed_ms=elapsed_ms(llm_started),
                stage="final_answer",
                model=agent.model_name,
                success=False,
                error_code=exc.__class__.__name__,
                options=final_answer_options,
            )
            raise

    return assistant_message, messages, llm_started


def run_simple_chat(
    agent: AgentLoop,
    user_input: str,
    task_state: TaskState,
    trace: AgentTrace,
    metrics: RuntimeMetrics,
    *,
    project_root: Path,
) -> str:
    """Run one lightweight chat-only model call with no tools."""

    session_context = (
        agent._prepare_provider_session_context(task_state.task_id, user_input)
        if agent._session_info is not None
        else None
    )

    guidance = resolve_guidance(agent, session_context, project_root)
    request_guidance, request_guidance_transition = guidance.request, guidance.transition
    trace.add_event(
        1,
        "request_guidance_resolved",
        "Request guidance resolved for the simple fast path.",
        success=True,
        data=request_guidance_trace_payload(
            request_guidance,
            stage="simple_fast_path",
            resolution_mode="fresh",
            guidance_changed_since_previous_request=(
                request_guidance_transition.guidance_changed_since_previous_request
            ),
            transition_note_included=(request_guidance_transition.transition_note_included),
        ),
    )

    messages = _messages(agent, user_input, session_context, guidance)
    final_answer_options = resolve_llm_call_options("final_answer", settings)
    context_budget_started = time.perf_counter()
    with metrics.measure("context_budget_ms"):
        if session_context is not None:
            session_context, messages, simple_compaction_count = _stabilize(
                agent,
                user_input,
                task_state,
                final_answer_options,
                session_context,
                messages,
            )
            context_budget_decision = agent._session_budget_decision(
                messages,
                [],
                runtime_lane="chat",
                compacted=simple_compaction_count > 0,
            )
        else:
            messages, context_budget_decision = apply_context_budget(
                messages,
                tools=[],
                runtime_lane="chat",
                task_state=task_state,
                config=context_budget_config_from_settings(settings),
                simple_chat=True,
                model_context_tokens=_model_context_tokens(agent.llm),
                model_input_tokens=_model_input_tokens(agent.llm),
                model_output_tokens=_model_output_tokens(agent.llm),
                reserved_output_tokens=_reserved_output_tokens(agent.llm, final_answer_options),
            )
    context_budget_elapsed = elapsed_ms(context_budget_started)
    metrics.record_context_budget(context_budget_decision, elapsed_ms=context_budget_elapsed)
    metrics.record_stage_payload(stage="context_budget", messages=messages, tools=[])
    trace.add_event(
        1,
        "context_budget",
        json.dumps(context_budget_decision.to_dict(), ensure_ascii=False),
        success=True,
    )
    if context_budget_decision.action == "compact":
        trace.add_event(
            1,
            "auto_compact",
            json.dumps(context_budget_decision.to_dict(), ensure_ascii=False),
            success=True,
        )
    validate_openai_tool_messages(messages)
    agent._check_session_interrupted()

    assistant_message, messages, llm_started = _complete(
        agent,
        task_state,
        user_input,
        metrics,
        session_context,
        messages,
        final_answer_options,
        request_guidance,
    )
    unexpected_calls = bool(message_tool_calls(assistant_message))
    metrics.record_llm_call(
        messages=messages,
        tools=[],
        elapsed_ms=elapsed_ms(llm_started),
        stage="final_answer",
        model=agent.model_name,
        success=not unexpected_calls,
        error_code="tools_disabled" if unexpected_calls else "",
        options=final_answer_options,
    )
    if unexpected_calls:
        agent.memory.add_user_message(user_input, task_id=task_state.task_id)
        return finish_rejected_turn(
            agent, task_state, trace, 1,
            RejectedTurn("tools_disabled", "当前回复不允许调用工具，模型请求的工具没有执行。"),
        )
    simple_session_assistant_message_id = agent._start_session_assistant_step()
    trace.add_event(
        1,
        "performance_stage",
        json.dumps(
            {
                "stage": "final_answer",
                "duration_ms": elapsed_ms(llm_started),
                "prompt_chars": metrics.prompt_chars_by_stage.get("final_answer", 0),
                "message_count": metrics.message_count_by_stage.get("final_answer", 0),
                "tool_schema_chars": metrics.tool_schema_chars_by_stage.get("final_answer", 0),
                "model": agent.model_name,
                "success": True,
                **_llm_profile_trace_fields(final_answer_options),
            },
            ensure_ascii=False,
        ),
        success=True,
    )
    trace.add_event(
        1,
        "llm_response",
        f"content_chars={len(assistant_message.content or '')} tool_calls={len(assistant_message.tool_calls or [])}",
    )
    provider_metadata = extract_provider_metadata(assistant_message)
    agent._record_session_assistant_output(
        simple_session_assistant_message_id,
        assistant_message,
    )
    agent._end_session_assistant_step(
        simple_session_assistant_message_id,
        finish=str(
            provider_metadata.get("finish_reason")
            or provider_metadata.get("provider_finish_reason")
            or "stop"
        ),
        provider_metadata=provider_metadata,
    )
    agent.memory.add_user_message(user_input, task_id=task_state.task_id)
    agent.memory.add_assistant_message(
        content=assistant_message.content,
        tool_calls=None,
        task_id=task_state.task_id,
        provider_metadata=provider_metadata,
    )
    task_state.is_finished = True
    task_state.mark_step_completed("final_summary", "Assistant produced simple chat final answer.")
    task_state.mark_step_completed("summarize_result", "Assistant produced simple chat final answer.")
    task_state.outcome_status = "completed"
    record_final_answer_path_once(
        trace,
        1,
        FinalAnswerPathDecision(
            path="direct_answer",
            trigger="no_tool_direct_answer",
            tools_disabled=True,
        ),
    )
    return agent._finish_with_trace(trace, task_state, assistant_message.content or "")
