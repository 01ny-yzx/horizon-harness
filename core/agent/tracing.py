"""Trace projections and performance fields for agent turns."""

from __future__ import annotations

import json
from typing import Any

from core.agent.contracts import RunContext, ToolScope
from core.agent.prompts import PreparedRequest
from core.agent.retry import InitialAgentTurnExecution
from core.message_validator import validate_openai_tool_messages
from core.prompt_pack import PromptPack
from core.request_guidance import request_guidance_trace_payload
from core.runtime_lane import RuntimeLaneDecision
from core.runtime_metrics import RuntimeMetrics, elapsed_ms
from core.simple_fast_path import SimpleFastPathDecision
from core.state import TaskState
from core.trace import AgentTrace
from core.unified_intent_capability import UnifiedIntentCapabilityDecision


def _runtime_lane_trace_summary(decision: RuntimeLaneDecision) -> str:
    return json.dumps(
        {
            "runtime_lane": decision.lane.value,
            "lane_profile": decision.metadata.get("lane_profile", decision.lane.value),
            "reason": decision.reason,
            "lane_reason": decision.metadata.get("lane_reason", decision.reason),
            "tool_groups": list(decision.tool_groups),
            "allowed_tool_groups": list(
                decision.metadata.get("allowed_tool_groups", list(decision.tool_groups))
            ),
            "allows_read": decision.allows_read,
            "allows_write": decision.allows_write,
            "allows_exec": decision.allows_exec,
            "allows_network": decision.allows_network,
            "access_mode": decision.access_mode,
            "budget_profile": decision.metadata.get("budget_profile", ""),
            "primary_capability": decision.metadata.get("primary_capability", ""),
            "primary_tool": decision.metadata.get("primary_tool", ""),
            "tool_required": decision.metadata.get("tool_required", False),
            "side_effect_required": decision.metadata.get("side_effect_required", False),
            "metadata": decision.metadata,
        },
        ensure_ascii=False,
        separators=(",", ":"),
    )


def _llm_profile_trace_fields(options: Any | None) -> dict[str, Any]:
    if options is None:
        return {}
    return {
        "llm_profile": str(getattr(options, "stage", "") or ""),
        "max_tokens": getattr(options, "max_tokens", None),
        "timeout": getattr(options, "timeout", None),
        "disable_reasoning": getattr(options, "disable_reasoning", None),
        "temperature": getattr(options, "temperature", None),
    }


def _latest_prompt_pack_trace_fields(metrics: RuntimeMetrics, stage: str) -> dict[str, Any]:
    records = metrics.prompt_packs_by_stage.get(stage) or []
    if not records:
        return {}
    latest = records[-1]
    return {
        "pack_name": str(latest.get("pack_name") or ""),
        "pack_prompt_chars": int(latest.get("prompt_chars", 0) or 0),
        "pack_message_count": int(latest.get("message_count", 0) or 0),
        "pack_system_chars": int(latest.get("system_chars", 0) or 0),
        "pack_tool_schema_chars": int(latest.get("tool_schema_chars", 0) or 0),
    }


def _simple_fast_path_trace_summary(
    decision: SimpleFastPathDecision, runtime_lane: RuntimeLaneDecision
) -> str:
    return json.dumps(
        {
            "enabled": decision.enabled,
            "reason": decision.reason,
            "runtime_lane": runtime_lane.lane.value,
            "tools": 0,
            "prompt_mode": "simple_chat",
            "metadata": decision.metadata,
        },
        ensure_ascii=False,
        separators=(",", ":"),
    )


def _unified_intent_capability_trace_summary(
    decision: UnifiedIntentCapabilityDecision,
) -> str:
    return json.dumps(
        {
            "enabled": decision.enabled,
            "dry_run": bool(decision.metadata.get("dry_run")),
            "route": decision.route,
            "confidence": decision.confidence,
            "planner_would_skip": decision.planner_would_skip,
            "reason": decision.reason,
            "required_capabilities": list(decision.required_capabilities),
            "requires_tools": decision.requires_tools,
            "requires_file_read": decision.requires_file_read,
            "requires_document_load": decision.requires_document_load,
            "requires_file_write": decision.requires_file_write,
            "requires_command_exec": decision.requires_command_exec,
            "requires_network": decision.requires_network,
            "requires_artifact_output": decision.requires_artifact_output,
            "requires_code_edit": decision.requires_code_edit,
            "requires_database": decision.requires_database,
            "requires_browser": decision.requires_browser,
            "requires_mcp": decision.requires_mcp,
            "requires_memory": decision.requires_memory,
            "requires_git": decision.requires_git,
            "requires_validation": decision.requires_validation,
            "requires_multi_step_planning": decision.requires_multi_step_planning,
            "fallback_reason": decision.fallback_reason,
            "metadata": decision.metadata,
        },
        ensure_ascii=False,
        separators=(",", ":"),
    )


def trace_initial(
    run: RunContext,
    prepared: PreparedRequest,
    initial_execution: InitialAgentTurnExecution,
    unified_capability_decision: UnifiedIntentCapabilityDecision | None,
    permission_provider_counts: dict[str, int],
) -> None:
    trace, initial_surface = run.trace, run.surface
    request_guidance, request_guidance_transition = run.guidance.request, run.guidance.transition
    initial_context_summary = prepared.prompt.summary
    initial_context_budget_decision = prepared.budget
    initial_options = prepared.options
    initial_result, initial_elapsed = initial_execution.result, initial_execution.elapsed_ms
    permission_names = initial_surface.tool_names
    permission_schema_chars = initial_surface.schema_chars
    trace.add_event(
        0,
        "request_guidance_resolved",
        "Request guidance resolved for the initial Agent request.",
        success=True,
        data=request_guidance_trace_payload(
            request_guidance,
            stage="initial_agent_turn",
            resolution_mode="fresh",
            guidance_changed_since_previous_request=(
                request_guidance_transition.guidance_changed_since_previous_request
            ),
            transition_note_included=(request_guidance_transition.transition_note_included),
        ),
    )
    trace.add_event(
        0,
        "agent_turn_context",
        json.dumps(
            {
                **initial_context_summary,
                "stage": "initial_agent_turn",
                "context_budget_action": initial_context_budget_decision.action,
                "context_budget_original_chars": initial_context_budget_decision.original_chars,
                "context_budget_final_chars": initial_context_budget_decision.final_chars,
            },
            ensure_ascii=False,
        ),
        success=initial_context_summary.get("agent_turn_current_user_count") == 1,
    )
    trace.add_event(
        0,
        "initial_tool_surface",
        json.dumps(
            {
                "tool_names": list(initial_surface.tool_names),
                "surface_mode": "registry_availability_permission",
                "tool_count": len(initial_surface.tool_names),
                "schema_chars": initial_surface.schema_chars,
                "access_mode": initial_surface.access_mode,
                "excluded_tools": list(initial_surface.excluded_tools),
                "exclusion_reasons": dict(initial_surface.exclusion_reasons),
                "permission_universe_tool_count": len(permission_names),
                "permission_universe_schema_chars": permission_schema_chars,
                "permission_universe_provider_counts": dict(permission_provider_counts),
                "source": initial_surface.source,
            },
            ensure_ascii=False,
        ),
        success=initial_surface.enabled,
    )
    initial_trace_data = {
        **initial_result.trace_summary(),
        "initial_tool_call_count": len(initial_result.tool_calls),
        "duration_ms": initial_elapsed,
        "profile": _llm_profile_trace_fields(initial_options),
    }
    trace.add_event(
        0,
        "initial_agent_turn",
        json.dumps(initial_trace_data, ensure_ascii=False),
        success=initial_result.mode != "terminal_failure",
    )
    for attempt_record in initial_execution.attempt_records:
        trace.add_event(
            0,
            "performance_stage",
            json.dumps(
                dict(attempt_record),
                ensure_ascii=False,
            ),
            success=bool(attempt_record.get("provider_success")),
        )
    if initial_result.mode == "terminal_failure":
        trace.add_event(
            0,
            "initial_agent_turn_failure",
            json.dumps(
                {
                    "failure_category": initial_result.failure_category,
                    "failure_reason": initial_result.failure_reason,
                    "error_code": initial_result.error_code,
                    "status_code": initial_result.status_code,
                    "retryable": initial_result.retryable,
                    "attempt_count": initial_result.attempt_count,
                    "retry_count": initial_result.retry_count,
                    "repair_reason": initial_result.repair_reason,
                    "provider_attempt_count": len(initial_execution.attempt_records),
                    "retry_delay_ms": initial_result.retry_delay_ms,
                    "retry_delay_source": initial_result.retry_delay_source,
                    "retry_wait_applied": initial_result.retry_wait_applied,
                    "retry_skipped_reason": initial_result.retry_skipped_reason,
                },
                ensure_ascii=False,
            ),
            success=False,
        )
    if unified_capability_decision is not None:
        trace.add_event(
            0,
            "unified_intent_capability",
            _unified_intent_capability_trace_summary(
                unified_capability_decision,
            ),
            success=True,
        )


def trace_prompt_compaction(
    run: RunContext,
    step: int,
    prompt_pack: PromptPack,
    agent_turn_context_summary: dict[str, Any],
) -> None:
    trace, metrics = run.trace, run.metrics
    metrics.record_prompt_pack(prompt_pack)
    metrics.record_prompt_pack_compaction(prompt_pack.metadata)
    compaction_payload = {
        "pack_name": prompt_pack.pack_name,
        "stage": prompt_pack.stage,
        "tool_surface_mode": str(prompt_pack.metadata.get("tool_surface_mode") or ""),
        "prompt_chars": prompt_pack.prompt_chars,
        "system_chars": prompt_pack.system_chars,
        "context_projection_chars": int(prompt_pack.metadata.get("context_projection_chars") or 0),
        "memory_message_count": int(prompt_pack.metadata.get("memory_message_count") or 0),
        "tool_schema_chars": prompt_pack.tool_schema_chars,
        "removed_sections": list(prompt_pack.metadata.get("duplicate_runtime_sections_removed") or []),
        "current_user_count": int(agent_turn_context_summary.get("agent_turn_current_user_count") or 0),
    }
    trace.add_event(
        step,
        "prompt_pack_compaction",
        json.dumps(compaction_payload, ensure_ascii=False),
        success=True,
        data=compaction_payload,
    )


def trace_budget(
    run: RunContext,
    step: int,
    scope: ToolScope,
    prepared: PreparedRequest,
    *,
    reusing_initial_agent_turn: bool,
    tool_scope_started: float,
    context_budget_elapsed: int,
) -> None:
    trace, metrics, initial_surface = run.trace, run.metrics, run.surface
    scoped_tool_names, scoped_tool_schemas, budget_decision = scope.names, scope.schemas, scope.budget
    messages, context_budget_decision = prepared.messages, prepared.budget
    prompt_pack, agent_turn_context_summary = prepared.prompt.pack, prepared.prompt.summary
    llm_stage = "agent_continuation"
    metrics.record_context_budget(context_budget_decision, elapsed_ms=context_budget_elapsed)
    metrics.record_agent_turn_context(agent_turn_context_summary)
    trace.add_event(
        step,
        "agent_turn_context",
        json.dumps(
            {
                **agent_turn_context_summary,
                "stage": llm_stage,
                "context_budget_action": context_budget_decision.action,
                "context_budget_original_chars": context_budget_decision.original_chars,
                "context_budget_final_chars": context_budget_decision.final_chars,
            },
            ensure_ascii=False,
        ),
        success=agent_turn_context_summary.get("agent_turn_current_user_count") == 1,
    )
    metrics.record_stage_payload(stage="context_budget", messages=messages, tools=scoped_tool_schemas)
    trace.add_event(
        step,
        "performance_stage",
        json.dumps(
            {
                "stage": "initial_agent_turn_reuse" if reusing_initial_agent_turn else prompt_pack.stage,
                "pack_name": prompt_pack.pack_name,
                "prompt_chars": prompt_pack.prompt_chars,
                "message_count": prompt_pack.message_count,
                "system_chars": prompt_pack.system_chars,
                "tool_schema_chars": prompt_pack.tool_schema_chars,
            },
            ensure_ascii=False,
        ),
        success=True,
    )
    trace.add_event(
        step,
        "performance_stage",
        json.dumps(
            {
                "stage": "tool_scope_budget",
                "duration_ms": elapsed_ms(tool_scope_started),
                "before_count": budget_decision.before_count,
                "after_count": budget_decision.after_count,
                "kept_tool_names": list(budget_decision.kept_tool_names),
                "removed_tool_names": list(budget_decision.removed_tool_names),
            },
            ensure_ascii=False,
        ),
        success=True,
    )
    trace.add_event(
        step,
        "performance_stage",
        json.dumps(
            {
                "stage": "context_budget",
                "duration_ms": context_budget_elapsed,
                "original_chars": context_budget_decision.original_chars,
                "final_chars": context_budget_decision.final_chars,
                "saved_chars": context_budget_decision.saved_chars,
                "message_count": len(messages),
                "tool_schema_chars": metrics.tool_schema_chars_by_stage.get("context_budget", 0),
            },
            ensure_ascii=False,
        ),
        success=True,
    )
    trace.add_event(
        step,
        "context_budget",
        json.dumps(context_budget_decision.to_dict(), ensure_ascii=False),
        success=True,
    )
    if context_budget_decision.action == "compact":
        trace.add_event(
            step,
            "performance_stage",
            json.dumps(
                {
                    "stage": "auto_compact",
                    "duration_ms": context_budget_elapsed,
                    "original_chars": context_budget_decision.original_chars,
                    "final_chars": context_budget_decision.final_chars,
                    "saved_chars": context_budget_decision.saved_chars,
                    "message_count": len(messages),
                    "tool_schema_chars": metrics.tool_schema_chars_by_stage.get("context_budget", 0),
                },
                ensure_ascii=False,
            ),
            success=True,
        )
        trace.add_event(
            step,
            "auto_compact",
            json.dumps(context_budget_decision.to_dict(), ensure_ascii=False),
            success=True,
        )
    validate_openai_tool_messages(messages)
    tool_schema_scope_trace = {
        "surface_mode": "registry_availability_permission",
        "surface_reason": "registry_availability_permission",
        "tool_count": len(scoped_tool_schemas),
        "tool_names": scoped_tool_names,
        "access_mode": initial_surface.access_mode,
    }
    trace.add_event(
        step,
        "tool_schema_scope",
        json.dumps(
            tool_schema_scope_trace,
            ensure_ascii=False,
        ),
        data=tool_schema_scope_trace,
    )


def trace_capabilities(
    task_state: TaskState,
    trace: AgentTrace,
    step: int,
    tool_name: str,
    capability_update: dict[str, Any],
) -> None:
    if capability_update["observation_success"]:
        witness_trace = {
            "observed_capability": capability_update["observed_capability"],
            "matched_required_capabilities": list(capability_update["matched_required_capabilities"]),
            "primary_capability": capability_update["primary_capability"],
            "primary_capability_matched": capability_update["primary_capability_matched"],
            "primary_witness_updated": capability_update["primary_witness_updated"],
            "tool_name": capability_update["tool_name"],
            "tool_call_id": capability_update["tool_call_id"],
            "target": capability_update["target"],
            "cumulative_satisfied_capabilities": list(capability_update["cumulative_satisfied_capabilities"]),
        }
        trace.add_event(
            step,
            "observation_capability_witness",
            json.dumps(witness_trace, ensure_ascii=False),
            tool_name=tool_name,
            success=True,
            data=witness_trace,
        )
    if capability_update["matched_required_capabilities"]:
        capability_trace = {
            "required_capability": str(capability_update["matched_required_capabilities"][0]),
            "observed_capability": capability_update["observed_capability"],
            "matched_required_capabilities": list(capability_update["matched_required_capabilities"]),
            "primary_capability": capability_update["primary_capability"],
            "primary_capability_matched": capability_update["primary_capability_matched"],
            "satisfying_tool": capability_update["tool_name"],
            "satisfying_tool_call_id": capability_update["tool_call_id"],
            "cumulative_satisfied_capabilities": list(capability_update["cumulative_satisfied_capabilities"]),
            "satisfied_capabilities": list(capability_update["cumulative_satisfied_capabilities"]),
            "pending_required_capabilities": list(capability_update["pending_required_capabilities"]),
            "pending_build_step_count": int(
                (task_state.metadata.get("build_step_contract") or {}).get("pending_count") or 0
            ),
        }
        trace.add_event(
            step,
            "capability_observation_satisfied",
            json.dumps(capability_trace, ensure_ascii=False),
            tool_name=tool_name,
            success=True,
            data=capability_trace,
        )
    if capability_update["observation_success"]:
        runtime_state_trace = {
            "observed_capability": capability_update["observed_capability"],
            "matched_required_capabilities": list(capability_update["matched_required_capabilities"]),
            "primary_capability_matched": capability_update["primary_capability_matched"],
            "explore_file_read_satisfied": bool(task_state.metadata.get("explore_file_read_satisfied")),
            "explore_file_read_path": task_state.metadata.get("explore_file_read_path", ""),
            "explore_file_read_content_available": bool(
                task_state.metadata.get("explore_file_read_content_available")
            ),
            "local_file_read_satisfied": bool(task_state.metadata.get("local_file_read_satisfied")),
            "local_file_read_path": task_state.metadata.get("local_file_read_path", ""),
            "local_file_read_content_available": bool(
                task_state.metadata.get("local_file_read_content_available")
            ),
            "primary_capability_satisfied": bool(task_state.metadata.get("primary_capability_satisfied")),
            "satisfied_capability": str(task_state.metadata.get("satisfied_capability") or ""),
            "satisfying_tool": str(task_state.metadata.get("satisfying_tool") or ""),
            "satisfying_tool_call_id": str(task_state.metadata.get("satisfying_tool_call_id") or ""),
            "satisfying_target": str(task_state.metadata.get("satisfying_target") or ""),
            "file_write_satisfied": bool(task_state.metadata.get("file_write_satisfied")),
            "file_write_tool": str(task_state.metadata.get("file_write_tool") or ""),
            "file_write_path": str(task_state.metadata.get("file_write_path") or ""),
            "file_write_tool_call_id": str(task_state.metadata.get("file_write_tool_call_id") or ""),
            "observed_capabilities": list(task_state.metadata.get("observed_capabilities") or []),
            "tool_required_effective": task_state.metadata.get("tool_required_effective"),
            "execution_mode_effective": task_state.metadata.get("execution_mode_effective"),
        }
        trace.add_event(
            step,
            "runtime_state",
            json.dumps(
                runtime_state_trace,
                ensure_ascii=False,
            ),
            tool_name=tool_name,
            success=True,
            data=runtime_state_trace,
        )
