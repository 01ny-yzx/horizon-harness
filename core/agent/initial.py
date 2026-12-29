"""Resolve the initial tool surface, open the first provider step and initialize the task."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

from config.settings import settings
from core.agent.capabilities import (
    _apply_mixed_capability_runtime_projection,
    _record_runtime_lane_metadata,
    _task_state_tool_plan,
)
from core.agent.contracts import PendingTurn, RunContext
from core.agent.prompts import PreparedRequest, PromptBuilder, resolve_guidance
from core.agent.retry import (
    InitialAgentTurnExecution,
    _execute_initial_agent_turn_with_retry,
)
from core.agent.tracing import (
    _runtime_lane_trace_summary,
    _simple_fast_path_trace_summary,
    trace_initial,
)
from core.finalization_path import (
    FinalAnswerPathDecision,
    record_final_answer_path_once,
)
from core.initial_agent_turn import (
    InitialAgentTurnResult,
    provider_supports_tools,
    task_state_from_initial_direct_answer,
    task_state_from_initial_failure,
    task_state_from_initial_tool_calls,
)
from core.initial_tool_surface import (
    InitialToolSurfaceDecision,
    build_initial_tool_surface,
    initial_agent_turn_tools,
)
from core.llm_call_profile import resolve_llm_call_options
from core.message_validator import validate_openai_tool_messages
from core.runtime_lane import resolve_runtime_lane
from core.runtime_metrics import RuntimeMetrics
from core.simple_fast_path import should_use_simple_fast_path
from core.trace import AgentTrace
from core.unified_intent_capability import apply_unified_intent_capability_metadata
from tools.registry import get_local_tool_schemas

if TYPE_CHECKING:
    from core.loop import AgentLoop


def _initial_response(
    agent: AgentLoop,
    user_input: str,
    root: Path,
    surface: InitialToolSurfaceDecision,
    metrics: RuntimeMetrics,
) -> tuple[PreparedRequest, InitialAgentTurnExecution]:
    context = agent._prepare_provider_session_context("", user_input)
    guidance = resolve_guidance(agent, context, root)
    summary = context.trace_summary()
    summary["runtime_model_identity_included"] = True
    guidance.update_summary(summary)
    builder = PromptBuilder(
        agent,
        user_input,
        initial_agent_turn_tools(surface),
        surface.access_mode,
        resolve_llm_call_options("initial_agent_turn", settings),
    )
    prepared = builder.prepare(context, builder.build(context, guidance, summary))
    validate_openai_tool_messages(prepared.messages)
    metrics.record_agent_turn_context(prepared.prompt.summary)

    def recover_overflow(result: InitialAgentTurnResult) -> list[dict[str, Any]] | None:
        nonlocal prepared
        recovered = builder.recover_overflow(prepared, result)
        if recovered is None:
            return None
        prepared = recovered
        return prepared.messages

    execution = _execute_initial_agent_turn_with_retry(
        llm=agent.llm,
        messages=prepared.messages,
        surface=surface,
        options=prepared.options,
        metrics=metrics,
        model=agent.model_name,
        check_interrupted=agent._check_session_interrupted,
        recover_overflow=recover_overflow,
    )
    if agent._session_info is None:
        agent._last_request_guidance_fingerprint = (
            prepared.prompt.guidance.request.effective_guidance_fingerprint
        )
    return prepared, execution


def _open_initial_step(
    agent: AgentLoop, result: InitialAgentTurnResult, surface: InitialToolSurfaceDecision
) -> str:
    if result.mode == "terminal_failure" or not surface.enabled or not provider_supports_tools(agent.llm):
        return ""
    assistant_id = agent._start_session_assistant_step()
    if not assistant_id:
        return ""
    agent._record_session_assistant_output(assistant_id, result.assistant_message)
    if result.mode != "direct_answer":
        return assistant_id
    metadata = result.provider_metadata
    agent._end_session_assistant_step(
        assistant_id,
        finish=str(metadata.get("finish_reason") or metadata.get("provider_finish_reason") or "stop"),
        provider_metadata=metadata,
    )
    return ""


def _start_task(
    agent: AgentLoop,
    user_input: str,
    root: Path,
    metrics: RuntimeMetrics,
    surface: InitialToolSurfaceDecision,
    prepared: PreparedRequest,
    execution: InitialAgentTurnExecution,
    provider_counts: dict[str, int],
) -> RunContext:
    initial_result, guidance = execution.result, prepared.prompt.guidance
    if initial_result.mode == "direct_answer":
        task_state = task_state_from_initial_direct_answer(user_input)
    elif initial_result.mode == "tool_calls":
        task_state = task_state_from_initial_tool_calls(
            initial_result,
            user_input,
            tool_specs=agent.tool_specs,
        )
    else:
        task_state = task_state_from_initial_failure(initial_result, user_input)
    unified_capability_decision = None
    if initial_result.mode != "terminal_failure":
        unified_capability_decision = apply_unified_intent_capability_metadata(task_state)
        metrics.record_pre_router(unified_capability_decision)
    task_state.user_id = agent.workspace.user_id
    task_state.project_id = agent.workspace.project_id
    task_state.workspace_id = agent.workspace.workspace_id

    task_state.memory_used = guidance.memory_used
    task_state.metadata.update(
        instruction_project_root=str(root),
        initial_instruction_paths=list(guidance.request.instruction_paths),
        initial_instruction_unavailable_paths=list(guidance.request.unavailable_instruction_paths),
    )
    trace = AgentTrace(task_state.task_id, user_input, task_state.task_type)
    run = RunContext(user_input, root, task_state, trace, metrics, surface, guidance)
    trace_initial(run, prepared, execution, unified_capability_decision, provider_counts)
    return run


def _finish_initial(agent: AgentLoop, run: RunContext, result: InitialAgentTurnResult) -> str:
    state = run.state
    failed = result.mode == "terminal_failure"
    answer = result.user_message if failed else result.content
    with run.metrics.measure("memory_prepare_ms"):
        agent.memory.begin_task(state.task_id, run.user_input, state.task_profile)
        agent.memory.add_user_message(run.user_input, task_id=state.task_id)
        agent.memory.add_assistant_message(content=answer, tool_calls=None, task_id=state.task_id)
    state.is_finished = True
    state.outcome_status = "failed" if failed else "completed"
    if failed:
        decision = FinalAnswerPathDecision(
            path="terminal_failure",
            trigger="initial_agent_turn_terminal_failure",
            outcome_kind="terminal_failure",
            tools_disabled=True,
            fallback_reason=result.failure_reason,
        )
    else:
        state.mark_step_completed("final_summary", "Initial agent turn produced direct final answer.")
        state.mark_step_completed("summarize_result", "Initial agent turn produced direct final answer.")
        decision = FinalAnswerPathDecision(
            path="direct_answer",
            trigger="initial_agent_turn_direct_answer",
            tools_disabled=True,
        )
    record_final_answer_path_once(run.trace, 0, decision)
    return agent._finish_with_trace(run.trace, state, answer)


def _prepare_memory(agent: AgentLoop, run: RunContext) -> bool:
    metrics, trace, task_state, user_input = run.metrics, run.trace, run.state, run.user_input
    with metrics.measure("memory_prepare_ms"):
        agent.memory.begin_task(task_state.task_id, user_input, task_state.task_profile)
        agent._apply_retired_execution_tool_request_guard(task_state)
        _apply_mixed_capability_runtime_projection(task_state)
        runtime_lane = resolve_runtime_lane(task_state, tool_plan=_task_state_tool_plan(task_state))
        _record_runtime_lane_metadata(task_state, runtime_lane)
        trace.add_event(
            0,
            "task_start",
            task_state.task_profile.format_for_prompt() if task_state.task_profile else task_state.task_type,
        )
        trace.add_event(0, "runtime_lane", _runtime_lane_trace_summary(runtime_lane))
        simple_fast_path = should_use_simple_fast_path(
            task_state, runtime_lane, _task_state_tool_plan(task_state)
        )
        trace.add_event(
            0,
            "simple_fast_path",
            _simple_fast_path_trace_summary(simple_fast_path, runtime_lane),
            success=simple_fast_path.enabled,
        )
        if not simple_fast_path.enabled:
            if task_state.task_type == "research":
                profile = task_state.task_profile
                trace.add_event(
                    0,
                    "research_trace",
                    (
                        f"research_needed={bool(profile and getattr(profile, 'needs_research', False))} "
                        f"search_queries=[] visited_urls=[] "
                        f"research_flow={getattr(profile, 'research_flow', []) if profile else []} final_summary=pending"
                    ),
                )
            agent.memory.add_document_note(agent.document_store.format_for_prompt())
            agent.memory.add_user_message(user_input, task_id=task_state.task_id)

    return simple_fast_path.enabled


def start_request(
    agent: AgentLoop,
    user_input: str,
    project_root: Path,
    metrics: RuntimeMetrics,
    access_mode: str,
) -> str | tuple[RunContext, PendingTurn | None]:
    """Finish an immediate reply or hand an unconsumed first turn to the tool loop."""
    surface = build_initial_tool_surface(agent.tool_specs, get_local_tool_schemas(), access_mode=access_mode)
    provider_counts: dict[str, int] = {}
    for name in surface.tool_names:
        provider = str(getattr(agent.tool_specs.get(name), "provider", "") or "unknown")
        provider_counts[provider] = provider_counts.get(provider, 0) + 1
    metrics.record_permission_tool_universe(
        tool_count=len(surface.tool_names), schema_chars=surface.schema_chars
    )
    prepared, execution = _initial_response(agent, user_input, project_root, surface, metrics)
    result = execution.result
    assistant_id = _open_initial_step(agent, result, surface)
    metrics.record_initial_agent_turn(
        execution,
        schema_chars=prepared.prompt.pack.tool_schema_chars,
        direct_tool_execution=result.mode == "tool_calls",
    )
    run = _start_task(agent, user_input, project_root, metrics, surface, prepared, execution, provider_counts)
    if result.mode == "terminal_failure" or (result.mode == "direct_answer" and result.content):
        return _finish_initial(agent, run, result)
    if _prepare_memory(agent, run):
        return agent._run_simple_fast_path(
            user_input, run.state, run.trace, metrics, project_root=project_root
        )
    pending = PendingTurn(result.assistant_message, assistant_id) if result.mode == "tool_calls" else None
    return run, pending
