"""Dispatch one provider batch in order, keeping grants and duplicate detection task-scoped."""

from __future__ import annotations

import json
import time
from typing import TYPE_CHECKING, Any

from core.agent.capabilities import (
    _tool_call_build_step_index,
    _tool_call_is_in_scoped_surface,
)
from core.agent.contracts import (
    AppliedToolOutcome,
    AssistantTurn,
    RunContext,
    ToolScope,
)
from core.agent.observations import apply_observation
from core.exact_tool_call_loop_guard import ExactToolCallLoopState
from core.runtime_metrics import elapsed_ms
from core.tool_call_grants import register_tool_call_grant
from core.tool_call_schema import (
    ToolCallEnvelope,
    ToolCallSource,
    build_structured_tool_call_envelope,
    tool_call_to_trace_dict,
)
from core.tool_observation import ToolObservation, make_blocked_observation

if TYPE_CHECKING:
    from core.loop import AgentLoop


def _register_grant(
    run: RunContext,
    step: int,
    tool_name: str,
    envelope: ToolCallEnvelope,
    scope: ToolScope,
) -> ToolObservation | None:
    task_state, trace = run.state, run.trace
    if envelope.source != ToolCallSource.STRUCTURED:
        # The execution boundary rejects non-structured sources.
        return None
    if not _tool_call_is_in_scoped_surface(envelope, scope.schemas):
        return make_blocked_observation(
            envelope,
            reason="tool_call_not_in_scoped_surface",
            error="The structured tool call is not available in the current task tool surface.",
            data={"code": "tool_call_not_in_scoped_surface", "stopped_before_execution": True},
        )
    grant_registration = register_tool_call_grant(
        task_state,
        call_id=envelope.call_id,
        provider_call_id=envelope.provider_call_id,
        canonical_name=envelope.canonical_name,
        executable_name=envelope.executable_name,
        arguments=envelope.parsed_arguments,
        source=envelope.source,
        step_index=_tool_call_build_step_index(task_state, envelope),
        raw_arguments=envelope.raw_arguments,
    )
    envelope.metadata["execution_grant_required"] = True
    envelope.metadata["grant_registered_arguments"] = dict(envelope.parsed_arguments)
    trace.add_event(
        step,
        "tool_call_grant_registered",
        json.dumps(grant_registration.trace_payload(), ensure_ascii=False),
        tool_name=tool_name,
        success=grant_registration.allowed,
        data=grant_registration.trace_payload(),
    )
    if not grant_registration.allowed:
        return make_blocked_observation(
            envelope,
            reason="tool_call_grant_registration_failed",
            error="The structured tool call could not be registered in the current task authorization domain.",
            data={"code": "tool_call_grant_registration_failed", "reason": grant_registration.reason},
        )

    return None


def _dispatch(
    agent: AgentLoop,
    run: RunContext,
    step: int,
    turn: AssistantTurn,
    tool_call: Any,
    exact_tool_call_loop_state: ExactToolCallLoopState,
) -> tuple[ToolCallEnvelope, ToolObservation]:
    task_state, metrics, trace = run.state, run.metrics, run.trace
    envelope = build_structured_tool_call_envelope(
        tool_call, mcp_registry=getattr(agent, "mcp_registry", None)
    )
    envelope.metadata["task_id"] = task_state.task_id
    envelope.metadata["session_assistant_message_id"] = turn.assistant_id
    tool_name = envelope.executable_name or envelope.tool_name
    action = tool_call_to_trace_dict(envelope)
    trace.add_event(step, "tool_call", json.dumps(action, ensure_ascii=False), tool_name=tool_name)

    agent._print_json_block("Action", action)

    blocked = _register_grant(run, step, tool_name, envelope, turn.tools)
    if blocked is not None:
        return envelope, blocked
    tool_started = time.perf_counter()
    observation_envelope = agent._execute_tool_envelope(
        task_state,
        envelope,
        exact_tool_call_loop_state=exact_tool_call_loop_state,
        trace=trace,
        step=step,
    )
    tool_elapsed = elapsed_ms(tool_started)
    real_execution = observation_envelope.data.get("real_execution") is True
    idempotent_replay = bool(observation_envelope.data.get("idempotent_replay"))
    stopped_before_execution = bool(observation_envelope.data.get("stopped_before_execution"))
    metrics.record_tool_execution(
        tool_name=tool_name,
        elapsed_ms=tool_elapsed,
        success=observation_envelope.success,
        error_code=observation_envelope.error_code,
        real_execution=real_execution,
        idempotent_replay=idempotent_replay,
        stopped_before_execution=stopped_before_execution,
    )
    trace.add_event(
        step,
        "performance_stage",
        json.dumps(
            {
                "stage": "tool_execution",
                "duration_ms": (tool_elapsed if real_execution else 0),
                "tool_name": tool_name,
                "tool_success": observation_envelope.success,
                "tool_error_code": observation_envelope.error_code,
                "real_execution": real_execution,
                "idempotent_replay": idempotent_replay,
                "stopped_before_execution": (stopped_before_execution),
            },
            ensure_ascii=False,
        ),
        tool_name=tool_name,
        success=observation_envelope.success,
    )

    return envelope, observation_envelope


def run_tool_batch(agent: AgentLoop, run: RunContext, step: int, turn: AssistantTurn) -> str | None:
    """Close every remaining call on terminal results. Never flush deferred notes twice."""
    task_state, trace = run.state, run.trace
    tool_calls = turn.message.tool_calls
    exact_calls = ExactToolCallLoopState()
    terminal_applied = AppliedToolOutcome(False)
    deferred_memory_notes: list[tuple[str, tuple[Any, ...], dict[str, Any]]] = []
    instruction_claims: set[str] = set()
    for index, tool_call in enumerate(tool_calls):
        task_state.metadata["pending_tool_call_count"] = len(tool_calls) - index

        envelope, observation = _dispatch(agent, run, step, turn, tool_call, exact_calls)
        terminal_applied = apply_observation(
            agent,
            run,
            step,
            turn,
            tool_call,
            envelope,
            observation,
            remaining=len(tool_calls) - index - 1,
            instruction_claims=instruction_claims,
            deferred_memory_notes=deferred_memory_notes,
        )
        if terminal_applied.terminal:
            agent._skip_remaining_tool_calls_after_terminal(
                tool_calls[index + 1 :],
                terminal_kind=terminal_applied.kind,
                trace=trace,
                step=step,
                task_state=task_state,
                assistant_message_id=turn.assistant_id,
            )
            agent._flush_deferred_memory_notes(deferred_memory_notes)
            break

    agent._end_session_assistant_step(
        turn.assistant_id,
        finish=turn.finish_reason or "tool_calls",
        provider_metadata=turn.provider_metadata,
    )
    if terminal_applied.terminal:
        return agent._finish_with_trace(trace, task_state, terminal_applied.final_answer)
    agent._flush_deferred_memory_notes(deferred_memory_notes)
    return None
