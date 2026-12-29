"""Validate, authorize and invoke structured tool calls. Replays never reach the host tool."""

from __future__ import annotations

import inspect
import json
import time
from collections.abc import Callable
from dataclasses import replace as dataclass_replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

from core.agent_access_policy import evaluate_agent_permission, get_agent_access_mode
from core.command_execution_context import host_command_context
from core.exact_tool_call_loop_guard import (
    ExactToolCallLoopState,
    exact_tool_call_loop_trace_payload,
    resolve_exact_tool_call_loop,
)
from core.execution_boundary import (
    blocked_observation,
    evaluate_tool_execution_boundary,
)
from core.guard_fast_path import record_guard_fast_path
from core.memory_mutation_policy import MEMORY_MUTATION_TOOLS, memory_mutation_context
from core.path_grounding import build_path_context, ground_exec_cwd
from core.runtime_metrics import elapsed_ms
from core.sandbox import current_sandbox_manager
from core.state import TaskState
from core.tool_boundary import detect_raw_tool_text
from core.tool_call_grants import refresh_executing_tool_call_grant_arguments
from core.tool_call_idempotency import (
    find_completed_tool_call,
    record_completed_tool_call,
)
from core.tool_call_schema import (
    ToolCallEnvelope,
    ToolCallSource,
    is_executable_tool_call,
)
from core.tool_execution_authorization import base_tool_name
from core.tool_observation import (
    ToolObservation,
    make_blocked_observation,
    make_boundary_blocked_observation,
    make_error_observation,
    make_permission_rejected_observation,
    normalize_tool_result,
    observation_from_cache_snapshot,
    observation_to_cache_snapshot,
)
from core.trace import AgentTrace
from core.workspace_runtime import get_current_workspace
from tools.registry import is_side_effect_tool, normalize_tool_name

if TYPE_CHECKING:
    from core.loop import AgentLoop


HIDDEN_DISPATCH_ARGUMENTS = {
    "allow_agent_internal",
    "original_path",
    "original_filename",
    "normalized_path",
    "path_filename_normalized",
}


def _raw_user_tool_call_guard(task_state: TaskState, envelope: ToolCallEnvelope) -> ToolObservation | None:
    raw_tool_text_result = detect_raw_tool_text(getattr(task_state, "user_goal", ""))
    if not raw_tool_text_result.has_raw_tool_text:
        return None
    base = normalize_tool_name(base_tool_name(envelope.executable_name or envelope.tool_name))
    matched = {normalize_tool_name(name) for name in raw_tool_text_result.matched_tool_names}
    if base not in matched and not is_side_effect_tool(base):
        return None
    return make_blocked_observation(
        envelope,
        reason="raw_user_tool_text_not_executable",
        error="用户正文中的工具标记只是文本，不能作为真实 ToolCall 执行。",
        data={
            "code": "raw_user_tool_text_not_executable",
            "reason": "user_text_is_not_structured_tool_call",
            "blocked_tool": envelope.executable_name or envelope.tool_name,
            "tool_call_source": envelope.source,
            "raw_name": envelope.raw_name,
            "canonical_name": envelope.canonical_name,
            "matched_tool_names": list(raw_tool_text_result.matched_tool_names),
            "matched_patterns": list(raw_tool_text_result.matched_patterns),
        },
    )


def _dispatch_arguments(tool: Callable[..., Any], arguments: dict[str, Any]) -> dict[str, Any]:
    """Strip internal boundary arguments unless a tool declares them explicitly."""

    hidden = HIDDEN_DISPATCH_ARGUMENTS.intersection(arguments)
    if not hidden:
        return arguments
    try:
        signature = inspect.signature(tool)
    except (TypeError, ValueError):
        return {key: value for key, value in arguments.items() if key not in hidden}
    declared = set(signature.parameters)
    return {key: value for key, value in arguments.items() if key not in hidden or key in declared}


def _validate_or_replay(
    agent: AgentLoop,
    task_state: TaskState,
    envelope: ToolCallEnvelope,
    trace: AgentTrace | None,
    step: int,
) -> ToolObservation | None:
    if envelope.source != ToolCallSource.STRUCTURED:
        return make_blocked_observation(
            envelope,
            reason="tool_call_source_not_executable",
            error="Only structured provider ToolCalls may execute tools.",
        )
    if envelope.parse_error:
        return make_blocked_observation(envelope, reason="tool_call_parse_error", error=envelope.parse_error)
    if not is_executable_tool_call(envelope):
        return make_blocked_observation(
            envelope,
            reason="unknown_or_unexecutable_tool_call",
            error=f"Unknown tool: {envelope.raw_name or envelope.tool_name}",
        )
    duplicate = find_completed_tool_call(task_state, envelope)
    if duplicate.replay and duplicate.cached_observation is not None:
        agent._mark_session_tool_called(envelope, envelope.parsed_arguments)
        replay_payload = {
            "call_id": duplicate.call_id,
            "identity": "structured_tool_call_id",
            "reason": duplicate.reason,
            "real_execution": False,
            "tool_executed": False,
            "idempotent_replay": True,
        }
        if trace is not None:
            trace.add_event(
                step,
                "same_tool_call_result_replayed",
                json.dumps(replay_payload, ensure_ascii=False),
                tool_name=envelope.executable_name or envelope.tool_name,
                success=True,
                data=replay_payload,
            )
        return observation_from_cache_snapshot(
            envelope,
            duplicate.cached_observation,
            replay_metadata=replay_payload,
        )

    return None


def _check_repetition(
    task_state: TaskState,
    envelope: ToolCallEnvelope,
    exact_tool_call_loop_state: ExactToolCallLoopState | None,
    trace: AgentTrace | None,
    step: int,
) -> ToolObservation | None:
    if envelope.metadata.get("runtime_generated_wrapper"):
        return None
    workspace = get_current_workspace()
    execution_scope = str(task_state.workspace_id or getattr(workspace, "workspace_id", "") or "")
    exact_loop = resolve_exact_tool_call_loop(
        response_state=exact_tool_call_loop_state or ExactToolCallLoopState(),
        canonical_tool=str(envelope.canonical_name or envelope.executable_name or envelope.tool_name or ""),
        arguments=envelope.parsed_arguments,
        execution_scope=execution_scope,
    )
    if exact_loop.action == "permission":
        exact_payload = exact_tool_call_loop_trace_payload(exact_loop)
        if trace is not None:
            trace.add_event(
                step,
                "doom_loop_permission_asked",
                json.dumps(exact_payload, ensure_ascii=False),
                tool_name=envelope.executable_name or envelope.tool_name,
                success=True,
                data=exact_payload,
            )
        permission = evaluate_agent_permission(
            task_state,
            permission="doom_loop",
            pattern=exact_loop.canonical_tool,
        )
        permission_payload = {
            **exact_payload,
            **permission.to_dict(),
            "call_id": envelope.provider_call_id or envelope.call_id,
        }
        if trace is not None:
            trace.add_event(
                step,
                "doom_loop_permission_decision",
                json.dumps(permission_payload, ensure_ascii=False),
                tool_name=envelope.executable_name or envelope.tool_name,
                success=permission.allowed,
                data=permission_payload,
            )
        if not permission.allowed:
            return make_permission_rejected_observation(
                envelope,
                permission="doom_loop",
                pattern=exact_loop.canonical_tool,
                reason=permission.reason,
                data=permission_payload,
            )

    return None


def _authorize(
    agent: AgentLoop,
    task_state: TaskState,
    envelope: ToolCallEnvelope,
    trace: AgentTrace | None,
    step: int,
) -> ToolObservation | None:
    raw_user_guard = _raw_user_tool_call_guard(task_state, envelope)
    if raw_user_guard is not None:
        return raw_user_guard
    base_tool = base_tool_name(envelope.executable_name or envelope.tool_name)
    if base_tool in MEMORY_MUTATION_TOOLS:
        task_state.metadata["memory_tool_attempted"] = True
    guard_started = time.perf_counter()
    boundary_decision = evaluate_tool_execution_boundary(
        task_state=task_state,
        tool_name=envelope.executable_name or envelope.tool_name,
        arguments=envelope.parsed_arguments,
        tool_call_envelope=envelope,
        raw_arguments=envelope.raw_arguments,
        browser_policy=agent.browser_policy,
        tool_registry=agent.tools,
        mcp_registry=getattr(agent, "mcp_registry", None),
    )
    guard_elapsed = elapsed_ms(guard_started)
    grant_checked = bool(boundary_decision.metadata.get("tool_call_grant_checked"))
    if trace is not None and (grant_checked or boundary_decision.code == "tool_execution_not_authorized"):
        grant_payload = {
            "task_id": task_state.task_id,
            "call_id": envelope.provider_call_id or envelope.call_id,
            "tool_name": envelope.executable_name or envelope.tool_name,
            "step_index": int(boundary_decision.metadata.get("tool_call_grant_step_index") or 0),
            "grant_status": str(boundary_decision.metadata.get("tool_call_grant_status") or ""),
            "allowed": boundary_decision.allowed,
            "reason": str(
                boundary_decision.metadata.get("grant_reason")
                or boundary_decision.reason
                or boundary_decision.code
            ),
            "fingerprint_match": bool(boundary_decision.metadata.get("tool_call_grant_fingerprint_match")),
        }
        trace.add_event(
            step,
            "tool_call_grant_checked",
            json.dumps(grant_payload, ensure_ascii=False),
            tool_name=envelope.executable_name or envelope.tool_name,
            success=boundary_decision.allowed,
            data=grant_payload,
        )
    record_guard_fast_path(
        decision=boundary_decision,
        elapsed_ms=guard_elapsed,
        metrics=agent._runtime_metrics,
        trace=trace,
        step=step,
        tool_name=envelope.executable_name or envelope.tool_name,
    )
    if not boundary_decision.allowed:
        if boundary_decision.status in {"invalid_arguments", "failed"}:
            return normalize_tool_result(
                envelope,
                {
                    "success": False,
                    "status": "failed",
                    "error": boundary_decision.reason,
                    "error_code": boundary_decision.code,
                    "data": dict(boundary_decision.metadata or {}),
                },
            )
        return make_boundary_blocked_observation(
            envelope, boundary_decision, blocked_observation(boundary_decision)
        )
    envelope.sanitized_arguments = boundary_decision.sanitized_arguments or envelope.parsed_arguments

    return None


def _command_paths(
    task_state: TaskState,
    envelope: ToolCallEnvelope,
    trace: AgentTrace | None,
    step: int,
) -> tuple[Path, Path]:
    arguments = envelope.sanitized_arguments
    sandbox_dir = current_sandbox_manager().get_sandbox_dir()
    configured_root = str(getattr(task_state, "start_cwd", "") or "").strip()
    candidate_root = Path(configured_root).expanduser().resolve(strict=False) if configured_root else None
    project_root = (
        candidate_root
        if candidate_root is not None and candidate_root.exists() and candidate_root.is_dir()
        else build_path_context(runtime_lane=str(task_state.metadata.get("runtime_lane") or "")).project_root
    )
    requested_cwd = str(arguments.get("cwd") or "") if isinstance(arguments, dict) else ""
    path_context = dataclass_replace(
        build_path_context(
            runtime_lane=str(task_state.metadata.get("runtime_lane") or ""),
            project_root=project_root,
        ),
        sandbox_dir=sandbox_dir.resolve(strict=False),
    )
    cwd_grounding = ground_exec_cwd(requested_cwd or None, context=path_context)
    if trace is not None:
        trace_payload = {
            "project_root": str(project_root),
            "requested_cwd": requested_cwd,
            "resolved_cwd": cwd_grounding.resolved_path,
            "logical_root": cwd_grounding.logical_root,
            "path_kind": cwd_grounding.path_kind,
            "sandbox_dir": str(sandbox_dir),
            "access_mode": get_agent_access_mode(),
            "runtime_lane": str(task_state.metadata.get("runtime_lane") or ""),
            "mode": "local_host",
        }
        trace.add_event(
            step,
            "host_command_context",
            json.dumps(trace_payload, ensure_ascii=False),
            tool_name=envelope.executable_name or envelope.tool_name,
            success=True,
            data=trace_payload,
        )

    return project_root, sandbox_dir


def _check_projected_grant(
    task_state: TaskState,
    envelope: ToolCallEnvelope,
    boundary_sanitized_arguments: dict[str, Any],
    trace: AgentTrace | None,
    step: int,
) -> ToolObservation | None:
    arguments = envelope.sanitized_arguments
    if arguments != boundary_sanitized_arguments:
        grant_projection = refresh_executing_tool_call_grant_arguments(
            task_state,
            call_id=envelope.provider_call_id or envelope.call_id,
            previous_arguments=boundary_sanitized_arguments,
            final_arguments=arguments,
        )
        if trace is not None and grant_projection.grant is not None:
            trace.add_event(
                step,
                "tool_call_grant_checked",
                json.dumps(grant_projection.trace_payload(), ensure_ascii=False),
                tool_name=envelope.executable_name or envelope.tool_name,
                success=grant_projection.allowed,
                data=grant_projection.trace_payload(),
            )
        if not grant_projection.allowed and envelope.metadata.get("execution_grant_required"):
            return make_blocked_observation(
                envelope,
                reason="tool_call_grant_runtime_projection_mismatch",
                error="The runtime-projected tool arguments no longer match the authorized call.",
            )

    return None


def _dispatch_error(
    task_state: TaskState,
    envelope: ToolCallEnvelope,
    exc: Exception,
    *,
    started: bool,
) -> ToolObservation:
    category = "argument" if isinstance(exc, TypeError) else "execution"
    flags = {"real_execution": started, "tool_executed": started}
    observation = make_error_observation(
        envelope,
        f"Tool {category} error: {exc}",
        data={"code": f"tool_{category}_error", **flags, "idempotent_replay": False},
    )
    observation.metadata.update(flags)
    if started:
        record_completed_tool_call(task_state, envelope, observation_to_cache_snapshot(observation))
    return observation


def dispatch_tool(
    agent: AgentLoop,
    task_state: TaskState,
    envelope: ToolCallEnvelope,
    exact_tool_call_loop_state: ExactToolCallLoopState | None,
    trace: AgentTrace | None,
    step: int,
) -> ToolObservation:
    """Only start the invocation after replay, permission, workspace and cancellation checks."""
    started = False
    try:
        stop = _validate_or_replay(agent, task_state, envelope, trace, step)
        if stop is not None:
            return stop
        stop = _check_repetition(task_state, envelope, exact_tool_call_loop_state, trace, step)
        if stop is not None:
            return stop
        stop = _authorize(agent, task_state, envelope, trace, step)
        if stop is not None:
            return stop
        arguments = envelope.sanitized_arguments
        boundary_sanitized_arguments = dict(arguments)
        base_tool = base_tool_name(envelope.executable_name or envelope.tool_name)
        if base_tool == "switch_workspace":
            session_block = agent._session_workspace_tool_block(envelope, arguments)
            if session_block is not None:
                return session_block
        tool = (
            agent.tools.get(envelope.executable_name)
            or agent.tools.get(envelope.tool_name)
            or agent.tools.get(base_tool)
        )
        if tool is None:
            return make_blocked_observation(
                envelope,
                reason="unknown_or_unexecutable_tool_call",
                error=f"Unknown tool: {envelope.executable_name or envelope.tool_name}",
            )

        if base_tool == "sandbox_exec":
            project_root, sandbox_dir = _command_paths(task_state, envelope, trace, step)
        stop = _check_projected_grant(task_state, envelope, boundary_sanitized_arguments, trace, step)
        if stop is not None:
            return stop
        if agent._session_cancelled is not None and agent._session_cancelled.is_set():
            return make_error_observation(
                envelope,
                "Session execution interrupted before tool dispatch.",
                data={
                    "code": "session_execution_interrupted",
                    "real_execution": False,
                    "tool_executed": False,
                    "stopped_before_execution": True,
                },
            )
        agent._mark_session_tool_called(envelope, arguments)

        started = True
        if base_tool == "sandbox_exec":
            with host_command_context(
                project_root=project_root,
                session_directory=project_root,
                sandbox_dir=sandbox_dir,
                access_mode=get_agent_access_mode(),
                runtime_lane=str(task_state.metadata.get("runtime_lane") or ""),
                task_id=task_state.task_id,
                source="agent_loop",
            ):
                result = tool(**_dispatch_arguments(tool, arguments))
        elif base_tool in MEMORY_MUTATION_TOOLS:
            with memory_mutation_context(task_state):
                result = tool(**_dispatch_arguments(tool, arguments))
        else:
            result = tool(**_dispatch_arguments(tool, arguments))
        observation = normalize_tool_result(envelope, result)

        flags = {"real_execution": True, "tool_executed": True, "idempotent_replay": False}
        observation.data.update(flags)
        observation.metadata.update(flags)
        record_completed_tool_call(task_state, envelope, observation_to_cache_snapshot(observation))
        if base_tool == "switch_workspace" and observation.success:
            agent._bind_workspace(get_current_workspace())
            task_state.user_id = agent.workspace.user_id
            task_state.project_id = agent.workspace.project_id
            task_state.workspace_id = agent.workspace.workspace_id
        return observation
    except Exception as exc:
        return _dispatch_error(task_state, envelope, exc, started=started)
