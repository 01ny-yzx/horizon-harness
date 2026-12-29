"""Render the terminal outcome from one bounded snapshot and record the chosen answer path."""

from __future__ import annotations

import json
import time
from typing import TYPE_CHECKING

from config.settings import settings
from core.agent.tracing import _llm_profile_trace_fields
from core.emergency_finalization import (
    build_emergency_finalization,
    build_emergency_finalization_trace_summary,
)
from core.final_responder import (
    build_final_responder_pack_from_snapshot,
    build_final_responder_trace_summary,
    validate_final_responder_message,
)
from core.finalization_context_budget import FinalizationContextBudgetDecision
from core.finalization_context_snapshot import FinalizationContextSnapshot
from core.finalization_outlet import resolve_finalization_outlet
from core.finalization_path import (
    FinalAnswerPathDecision,
    record_final_answer_path_once,
)
from core.llm_call_profile import resolve_llm_call_options
from core.message_validator import validate_openai_tool_messages
from core.prompt_pack import PromptPack
from core.runtime_metrics import elapsed_ms
from core.state import TaskState
from core.tool_outcome_resolution import ToolOutcomeResolution
from core.trace import AgentTrace
from providers.base import extract_provider_metadata

if TYPE_CHECKING:
    from core.loop import AgentLoop


def render_terminal_answer(
    agent: AgentLoop,
    task_state: TaskState,
    outcome: ToolOutcomeResolution,
    trace: AgentTrace,
    step: int,
    *,
    trigger: str = "terminal_outcome",
    snapshot: FinalizationContextSnapshot | None = None,
    budget_decision: FinalizationContextBudgetDecision | None = None,
) -> str:
    """Resolve terminal outcomes through the responder and emergency outlet."""

    outlet = resolve_finalization_outlet(task_state, outcome)
    current_snapshot = snapshot or agent._build_finalization_snapshot(
        task_state=task_state,
        outcome=outcome,
        trace=trace,
        step=step,
        finalization_mode=str(task_state.metadata.get("finalization_mode") or ""),
        finalization_reason=str(getattr(outcome, "reason", "") or ""),
    )
    current_budget = budget_decision
    if current_budget is None:
        final_options = resolve_llm_call_options("final_answer", settings)
        current_snapshot, current_budget = agent._budget_and_record_finalization_snapshot(
            snapshot=current_snapshot,
            trace=trace,
            step=step,
            llm_options=final_options,
        )
    trace_payload = {
        "kind": outlet.kind,
        "reason": outlet.reason,
        "policy_code": outlet.policy_code,
        "outcome_kind": outcome.kind,
        "fallback": False,
        "snapshot_hash": current_snapshot.snapshot_hash,
    }
    trace.add_event(
        step,
        "finalization_outlet",
        json.dumps(trace_payload, ensure_ascii=False),
        tool_name=outcome.tool,
        success=outlet.kind == "terminal_responder",
    )
    if not current_snapshot.coverage_complete or not current_budget.budget_satisfied:
        skip_reason = (
            "finalization_context_incomplete"
            if not current_snapshot.coverage_complete
            else "finalization_context_budget_unsatisfied"
        )
        return emergency_answer(
            agent,
            task_state,
            outcome,
            trace,
            step,
            snapshot=current_snapshot,
            reason=skip_reason,
            fallback_reason=skip_reason,
            path_trigger=skip_reason,
            llm_skipped=True,
            skip_reason=skip_reason,
        )
    if outlet.kind == "terminal_responder":
        final_answer = _build_terminal_responder_from_tool_outcome(
            agent,
            task_state,
            outcome,
            trace,
            step,
            snapshot=current_snapshot,
        )
        if final_answer:
            llm_final_trigger = (
                "partial_outcome_policy_blocked"
                if outlet.reason == "partial_outcome_with_policy_block"
                else trigger
            )
            record_final_answer_path_once(
                trace,
                step,
                FinalAnswerPathDecision(
                    path="llm_final",
                    trigger=llm_final_trigger,
                    outcome_kind=outcome.kind,
                    tool=outcome.tool,
                    tools_disabled=True,
                    policy_code=outlet.policy_code,
                    snapshot_hash=current_snapshot.snapshot_hash,
                ),
            )
            return final_answer
        fallback_reason = str(
            task_state.metadata.get("last_terminal_responder_reject_reason") or "terminal_responder_unusable"
        )
        trace.add_event(
            step,
            "finalization_outlet",
            json.dumps(
                {**trace_payload, "fallback": True, "fallback_reason": fallback_reason}, ensure_ascii=False
            ),
            tool_name=outcome.tool,
            success=False,
        )
        record_snapshot_reuse(
            agent,
            snapshot=current_snapshot,
            trace=trace,
            step=step,
            original_consumer="terminal_responder",
            next_consumer="emergency_finalization",
        )
        return emergency_answer(
            agent,
            task_state,
            outcome,
            trace,
            step,
            snapshot=current_snapshot,
            reason="terminal_responder_unusable",
            fallback_reason=fallback_reason,
            path_trigger="terminal_responder_rejected",
        )
    return emergency_answer(
        agent,
        task_state,
        outcome,
        trace,
        step,
        snapshot=current_snapshot,
        reason="outlet_emergency_fallback",
        fallback_reason=str(outlet.reason or "non_terminal_outcome"),
        path_trigger="outlet_emergency_fallback",
    )


def emergency_answer(
    agent: AgentLoop,
    task_state: TaskState,
    outcome: ToolOutcomeResolution,
    trace: AgentTrace,
    step: int,
    *,
    snapshot: FinalizationContextSnapshot,
    reason: str,
    fallback_reason: str,
    path_trigger: str,
    llm_skipped: bool = False,
    skip_reason: str = "",
) -> str:
    metrics = agent._runtime_metrics
    trace.add_event(
        step,
        "emergency_finalization_started",
        json.dumps(
            {
                "reason": reason,
                "fallback_reason": fallback_reason,
                "tools_executed": False,
                "llm_skipped": bool(llm_skipped),
                "skip_reason": str(skip_reason or ""),
                "snapshot_hash": snapshot.snapshot_hash,
            },
            ensure_ascii=False,
        ),
        tool_name=outcome.tool,
        success=False,
    )
    if metrics is None:
        result = build_emergency_finalization(
            snapshot,
            reason=reason,
            fallback_reason=fallback_reason,
        )
    else:
        with metrics.measure("final_answer_ms"):
            result = build_emergency_finalization(
                snapshot,
                reason=reason,
                fallback_reason=fallback_reason,
            )
    emergency_summary = build_emergency_finalization_trace_summary(result)
    emergency_summary["snapshot_hash"] = snapshot.snapshot_hash
    trace.add_event(
        step,
        "emergency_finalization_fallback",
        json.dumps(
            emergency_summary,
            ensure_ascii=False,
        ),
        tool_name=outcome.tool,
        success=True,
    )
    record_final_answer_path_once(
        trace,
        step,
        FinalAnswerPathDecision(
            path="emergency_fallback",
            trigger=path_trigger,
            outcome_kind=outcome.kind,
            tool=outcome.tool,
            tools_disabled=True,
            policy_code=str(getattr(outcome, "policy_code", "") or ""),
            fallback_reason=fallback_reason,
            snapshot_hash=snapshot.snapshot_hash,
        ),
    )
    return result.content


def _build_terminal_responder_from_tool_outcome(
    agent: AgentLoop,
    task_state: TaskState,
    outcome: ToolOutcomeResolution,
    trace: AgentTrace,
    step: int,
    *,
    snapshot: FinalizationContextSnapshot,
) -> str:
    """Run the tools-disabled terminal responder."""

    outlet = resolve_finalization_outlet(task_state, outcome)
    if outlet.kind != "terminal_responder":
        return ""
    task_state.metadata.pop("last_terminal_responder_reject_reason", None)
    task_state.metadata.pop("last_terminal_responder_exception", None)
    metrics = agent._runtime_metrics
    prompt_pack = build_final_responder_pack_from_snapshot(snapshot)
    _record_isolated_finalization_pack(
        agent,
        prompt_pack=prompt_pack,
        trace=trace,
        step=step,
        tool_name=outcome.tool,
    )
    trace.add_event(
        step,
        "terminal_responder_pack",
        json.dumps(
            build_final_responder_trace_summary(prompt_pack=prompt_pack),
            ensure_ascii=False,
        ),
        tool_name=outcome.tool,
        success=True,
    )
    if metrics is not None:
        metrics.record_prompt_pack(prompt_pack)
    messages = prompt_pack.messages
    llm_options = resolve_llm_call_options("final_answer", settings)
    if metrics is not None:
        metrics.record_stage_payload(stage="context_budget", messages=messages, tools=[])
    validate_openai_tool_messages(messages)
    llm_started = time.perf_counter()
    try:
        assistant_message = agent.llm.chat(messages=messages, tools=[], options=llm_options)
    except Exception as exc:
        agent._fail_session_assistant_step(
            agent._start_session_assistant_step(),
            error="Final responder provider turn failed.",
            error_code=exc.__class__.__name__,
        )
        task_state.metadata["last_terminal_responder_reject_reason"] = "provider_exception"
        task_state.metadata["last_terminal_responder_exception"] = exc.__class__.__name__
        if metrics is not None:
            metrics.record_llm_call(
                messages=messages,
                tools=[],
                elapsed_ms=elapsed_ms(llm_started),
                stage="final_answer",
                model=agent.model_name,
                success=False,
                error_code=exc.__class__.__name__,
                options=llm_options,
            )
        trace.add_event(
            step,
            "terminal_responder_llm",
            json.dumps(
                {
                    "success": False,
                    "error_code": exc.__class__.__name__,
                    "tools_disabled": True,
                    "snapshot_hash": snapshot.snapshot_hash,
                    **_llm_profile_trace_fields(llm_options),
                },
                ensure_ascii=False,
            ),
            tool_name=outcome.tool,
            success=False,
        )
        return ""
    llm_elapsed = elapsed_ms(llm_started)
    if metrics is not None:
        metrics.record_llm_call(
            messages=messages,
            tools=[],
            elapsed_ms=llm_elapsed,
            stage="final_answer",
            model=agent.model_name,
            success=True,
            options=llm_options,
        )
    validation = validate_final_responder_message(assistant_message)
    trace.add_event(
        step,
        "terminal_responder_llm",
        json.dumps(
            {
                "success": validation.accepted,
                "content_chars": validation.content_chars,
                "tool_call_count": validation.tool_call_count,
                "reject_reason": validation.reject_reason,
                "tools_disabled": True,
                "duration_ms": llm_elapsed,
                "pack_name": prompt_pack.pack_name,
                "snapshot_hash": snapshot.snapshot_hash,
                **_llm_profile_trace_fields(llm_options),
            },
            ensure_ascii=False,
        ),
        tool_name=outcome.tool,
        success=validation.accepted,
    )
    validation_summary = build_final_responder_trace_summary(validation=validation)
    validation_summary["snapshot_hash"] = snapshot.snapshot_hash
    trace.add_event(
        step,
        "terminal_responder_validation",
        json.dumps(
            validation_summary,
            ensure_ascii=False,
        ),
        tool_name=outcome.tool,
        success=validation.accepted,
    )
    if not validation.accepted:
        task_state.metadata["last_terminal_responder_reject_reason"] = (
            validation.reject_reason or "validation_rejected"
        )
        return ""
    # Terminal replies cannot request tools. Publish only the accepted answer.
    final_provider_metadata = extract_provider_metadata(assistant_message)
    final_session_assistant_message_id = agent._start_session_assistant_step()
    agent._record_session_assistant_output(final_session_assistant_message_id, assistant_message)
    agent._end_session_assistant_step(
        final_session_assistant_message_id,
        finish=str(
            final_provider_metadata.get("finish_reason")
            or final_provider_metadata.get("provider_finish_reason")
            or "stop"
        ),
        provider_metadata=final_provider_metadata,
    )
    task_state.metadata.pop("last_terminal_responder_reject_reason", None)
    task_state.metadata.pop("last_terminal_responder_exception", None)
    return validation.content


def _record_isolated_finalization_pack(
    agent: AgentLoop,
    *,
    prompt_pack: PromptPack,
    trace: AgentTrace,
    step: int,
    tool_name: str = "",
) -> None:
    payload = {
        "snapshot_hash": str(prompt_pack.metadata.get("snapshot_hash") or ""),
        "pack_name": prompt_pack.pack_name,
        "stage": prompt_pack.stage,
        "message_count": prompt_pack.message_count,
        "tools_disabled": True,
        "tool_schema_chars": prompt_pack.tool_schema_chars,
        "memory_message_count": int(prompt_pack.metadata.get("memory_message_count") or 0),
    }
    trace.add_event(
        step,
        "isolated_finalization_pack",
        json.dumps(payload, ensure_ascii=False),
        tool_name=tool_name,
        success=(prompt_pack.message_count == 2 and prompt_pack.tool_schema_chars == 0),
        data=payload,
    )
    metrics = agent._runtime_metrics
    if metrics is not None:
        metrics.record_isolated_finalization_pack(prompt_pack.metadata)


def record_snapshot_reuse(
    agent: AgentLoop,
    *,
    snapshot: FinalizationContextSnapshot,
    trace: AgentTrace,
    step: int,
    original_consumer: str,
    next_consumer: str,
) -> None:
    payload = {
        "snapshot_hash": snapshot.snapshot_hash,
        "original_consumer": original_consumer,
        "next_consumer": next_consumer,
        "rebuilt": False,
    }
    trace.add_event(
        step,
        "finalization_snapshot_reused",
        json.dumps(payload, ensure_ascii=False),
        success=True,
        data=payload,
    )
    metrics = agent._runtime_metrics
    if metrics is not None:
        metrics.record_finalization_snapshot_reuse()
