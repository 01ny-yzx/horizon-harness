"""Apply tool observations to evidence, conversational memory and the batch contract."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

from core.agent.capabilities import (
    _path_grounding_from_observation,
    update_primary_capability_satisfied,
)
from core.agent.contracts import AppliedToolOutcome, AssistantTurn, RunContext
from core.agent.tracing import trace_capabilities
from core.build_step_contract import (
    build_step_progress_summary,
    is_initial_tool_batch_contract,
    update_build_step_contract_with_observation,
)
from core.observation_compaction import (
    compact_observation_for_model,
    observation_compaction_summary,
)
from core.state import TaskState
from core.tool_call_grants import (
    GRANT_BLOCKED,
    GRANT_COMPLETED,
    GRANT_FAILED,
    mark_tool_call_grant_state,
)
from core.tool_call_schema import ToolCallEnvelope
from core.tool_execution_authorization import base_tool_name
from core.tool_observation import (
    ToolObservation,
    is_recoverable_observation,
    observation_summary,
    observation_to_legacy_dict,
    observation_to_trace_dict,
)
from core.tool_outcome_resolution import ToolOutcomeResolution, resolve_tool_outcome
from core.trace import AgentTrace

if TYPE_CHECKING:
    from core.loop import AgentLoop


def _record_initial_tool_batch_completion(
    task_state: TaskState,
    trace: AgentTrace,
    step: int,
) -> None:
    metadata = task_state.metadata if isinstance(task_state.metadata, dict) else {}
    contract = metadata.get("build_step_contract")
    if (
        not isinstance(contract, dict)
        or not is_initial_tool_batch_contract(contract)
        or not contract.get("all_steps_resolved")
    ):
        return

    steps = [item for item in contract.get("steps") or [] if isinstance(item, dict)]
    payload = {
        "tool_count": len(steps),
        "completed_count": int(contract.get("completed_count") or 0),
        "failed_count": int(contract.get("failed_count") or 0),
        "blocked_count": int(contract.get("blocked_count") or 0),
        "call_ids": [str(item.get("call_id") or "") for item in steps],
        "tool_names": [str(item.get("chosen_tool_name") or item.get("tool_name") or "") for item in steps],
        "all_steps_resolved": True,
    }
    metadata.update(
        {
            "initial_tool_batch_complete": True,
            "initial_tool_batch_completed_count": payload["completed_count"],
            "initial_tool_batch_failed_count": payload["failed_count"],
            "initial_tool_batch_blocked_count": payload["blocked_count"],
            "agent_continuation_ready": True,
            "finalization_tools_disabled": False,
            "observation_completion_skip_next_tool_call": False,
        }
    )
    if metadata.get("finalization_mode") == "build_step_contract_resolved":
        metadata.pop("finalization_mode", None)
    if metadata.get("initial_tool_batch_complete_trace_recorded"):
        return
    trace.add_event(
        step,
        "initial_tool_batch_complete",
        json.dumps(payload, ensure_ascii=False),
        success=True,
        data=payload,
    )
    metadata["initial_tool_batch_complete_trace_recorded"] = True


def _update_contract(
    run: RunContext,
    step: int,
    tool_name: str,
    execution_arguments: dict[str, Any],
    observation_envelope: ToolObservation,
) -> None:
    task_state, metrics, trace = run.state, run.metrics, run.trace
    build_contract = task_state.metadata.get("build_step_contract")
    if isinstance(build_contract, dict) and build_contract.get("steps"):
        updated_contract = (
            {}
            if (is_initial_tool_batch_contract(build_contract) and build_contract.get("all_steps_resolved"))
            else update_build_step_contract_with_observation(
                build_contract,
                tool_name=tool_name,
                observation=observation_envelope,
                execution_arguments=execution_arguments,
            )
        )
        if updated_contract:
            task_state.metadata["build_step_contract"] = updated_contract
            progress_summary = (
                updated_contract.get("last_progress")
                if isinstance(updated_contract.get("last_progress"), dict)
                else build_step_progress_summary(updated_contract, last_tool=tool_name)
            )
            metrics.record_build_step_progress(progress_summary)
            trace.add_event(
                step,
                "build_step_progress",
                json.dumps(progress_summary, ensure_ascii=False),
                tool_name=tool_name,
                success=observation_envelope.success,
            )
            if progress_summary.get("repeat_tool_warning"):
                trace.add_event(
                    step,
                    "build_step_contract_repeat_tool_warning",
                    json.dumps(progress_summary, ensure_ascii=False),
                    tool_name=tool_name,
                    success=False,
                )
            if progress_summary.get("unexpected_tool_warning"):
                trace.add_event(
                    step,
                    "build_step_contract_unexpected_tool_warning",
                    json.dumps(progress_summary, ensure_ascii=False),
                    tool_name=tool_name,
                    success=False,
                )
            _record_initial_tool_batch_completion(task_state, trace, step)


def _trace_observation(
    run: RunContext,
    step: int,
    tool_name: str,
    envelope: ToolCallEnvelope,
    observation_envelope: ToolObservation,
) -> None:
    metrics, trace = run.metrics, run.trace
    if observation_envelope.content_ref:
        ref_reused = bool(observation_envelope.data.get("content_ref_reused"))
        idempotent_replay = bool(observation_envelope.data.get("idempotent_replay"))
        result_store_payload = {
            "call_id": observation_envelope.provider_call_id or observation_envelope.call_id,
            "tool": observation_envelope.tool_name,
            "content_ref": observation_envelope.content_ref,
            "chars": observation_envelope.content_chars,
            "bytes": observation_envelope.content_bytes,
            "sha256": observation_envelope.content_sha256,
            "externalized": observation_envelope.content_externalized,
            "ref_reused": ref_reused,
            "idempotent_replay": idempotent_replay,
        }
        metrics.record_tool_result_reference(
            externalized=observation_envelope.content_externalized,
            reused=ref_reused,
            idempotent_replay=idempotent_replay,
        )
        trace.add_event(
            step,
            "tool_result_externalized",
            json.dumps(result_store_payload, ensure_ascii=False),
            tool_name=tool_name,
            success=True,
            data=result_store_payload,
        )
    trace.add_event(
        step,
        "observation",
        observation_summary(observation_envelope),
        tool_name=tool_name,
        success=observation_envelope.success,
    )
    if is_recoverable_observation(observation_envelope):
        recoverable_trace = {
            "tool": tool_name,
            "call_id": str(envelope.provider_call_id or envelope.call_id or ""),
            "error_code": observation_envelope.error_code,
            "recovery_reason": observation_envelope.recovery_reason,
            "recoverable": True,
        }
        trace.add_event(
            step,
            "recoverable_tool_observation",
            json.dumps(recoverable_trace, ensure_ascii=False),
            tool_name=tool_name,
            success=False,
            data=recoverable_trace,
        )
    path_grounding = _path_grounding_from_observation(observation_envelope)
    if path_grounding:
        trace.add_event(
            step,
            "path_grounding",
            json.dumps(path_grounding, ensure_ascii=False),
            tool_name=tool_name,
            success=observation_envelope.success,
        )


def _store_observation(
    agent: AgentLoop,
    run: RunContext,
    step: int,
    tool_name: str,
    tool_call: Any,
    envelope: ToolCallEnvelope,
    observation_envelope: ToolObservation,
) -> None:
    task_state, metrics, trace = run.state, run.metrics, run.trace
    _trace_observation(run, step, tool_name, envelope, observation_envelope)
    capability_update = update_primary_capability_satisfied(
        task_state,
        tool_name=tool_name,
        tool_spec=agent.tool_specs.get(base_tool_name(tool_name)),
        observation=observation_envelope,
        tool_call_id=tool_call.id,
    )

    trace_capabilities(task_state, trace, step, tool_name, capability_update)
    compacted_observation = compact_observation_for_model(
        observation_envelope,
        runtime_lane=str(task_state.metadata.get("runtime_lane") or ""),
    )
    compaction_summary = observation_compaction_summary(compacted_observation)
    metrics.record_observation_compaction(compaction_summary, step=step)
    trace.add_event(
        step,
        "observation_compaction",
        json.dumps(compaction_summary, ensure_ascii=False),
        tool_name=tool_name,
        success=observation_envelope.success,
    )
    model_observation_json = str(compacted_observation.get("model_observation_json") or "")
    agent._print_json_block("Observation", observation_to_trace_dict(observation_envelope))

    agent.memory.add_tool_observation(
        tool_call_id=tool_call.id,
        tool_name=tool_name,
        observation_json=model_observation_json,
        task_id=task_state.task_id,
    )


def _settle_grant(
    run: RunContext,
    step: int,
    tool_name: str,
    envelope: ToolCallEnvelope,
    observation_envelope: ToolObservation,
) -> None:
    task_state, trace = run.state, run.trace
    grant_status = (
        GRANT_COMPLETED
        if observation_envelope.success
        else GRANT_BLOCKED
        if observation_envelope.status in {"blocked", "rejected", "denied"}
        else GRANT_FAILED
    )
    grant_state = mark_tool_call_grant_state(
        task_state,
        envelope.provider_call_id or envelope.call_id,
        grant_status,
    )
    if grant_state.grant is not None:
        trace.add_event(
            step,
            "tool_call_grant_state",
            json.dumps(grant_state.trace_payload(), ensure_ascii=False),
            tool_name=tool_name,
            success=grant_state.allowed and grant_status == GRANT_COMPLETED,
            data=grant_state.trace_payload(),
        )


def apply_observation(
    agent: AgentLoop,
    run: RunContext,
    step: int,
    turn: AssistantTurn,
    tool_call: Any,
    envelope: ToolCallEnvelope,
    observation_envelope: ToolObservation,
    *,
    remaining: int,
    instruction_claims: set[str],
    deferred_memory_notes: list[tuple[str, tuple[Any, ...], dict[str, Any]]],
) -> AppliedToolOutcome:
    task_state = run.state
    tool_name = envelope.executable_name or envelope.tool_name
    agent._attach_nearby_instruction_context(
        observation_envelope,
        project_root=run.project_root,
        system_paths=turn.system_paths,
        loaded_paths=turn.visible_paths,
        claimed_paths=instruction_claims,
    )
    observation = observation_to_legacy_dict(observation_envelope)
    agent._settle_session_tool(
        turn.assistant_id,
        str(envelope.provider_call_id or envelope.call_id or ""),
        observation_envelope,
    )
    _settle_grant(run, step, tool_name, envelope, observation_envelope)
    execution_arguments = envelope.sanitized_arguments or envelope.parsed_arguments
    _store_observation(agent, run, step, tool_name, tool_call, envelope, observation_envelope)
    task_state.metadata["pending_tool_call_count"] = remaining
    if remaining:
        agent._update_task_state_with_deferred_memory_notes(
            task_state,
            tool_name,
            execution_arguments,
            observation,
            deferred_memory_notes,
        )
    else:
        agent._update_task_state(task_state, tool_name, execution_arguments, observation)

    _update_contract(run, step, tool_name, execution_arguments, observation_envelope)
    agent._print_json_block("Task State", task_state.to_dict())
    return _resolve_outcome(agent, run, step, tool_name, execution_arguments, observation)


def _resolve_outcome(
    agent: AgentLoop,
    run: RunContext,
    step: int,
    tool_name: str,
    execution_arguments: dict[str, Any],
    observation: dict[str, Any],
) -> AppliedToolOutcome:
    task_state, trace = run.state, run.trace
    outcome = resolve_tool_outcome(
        task_state=task_state,
        tool_name=tool_name,
        arguments=execution_arguments,
        observation=observation,
    )
    disposition_data = (
        dict(outcome.metadata.get("failure_disposition_decision") or {})
        if isinstance(outcome.metadata, dict)
        else {}
    )
    if outcome.failure_disposition != "none":
        failure_trace = {
            "disposition": outcome.failure_disposition,
            "outcome_kind": outcome.kind,
            "reason": outcome.reason,
            "tool": tool_name,
            "error_code": str(disposition_data.get("error_code") or observation.get("error_code") or ""),
            "policy_code": str(
                disposition_data.get("policy_code")
                or outcome.policy_code
                or observation.get("policy_code")
                or ""
            ),
            "recoverable": bool(observation.get("recoverable")),
            "recovery_reason": str(observation.get("recovery_reason") or ""),
            "authoritative_target": bool(disposition_data.get("authoritative_target")),
            "target_path": str(disposition_data.get("target_path") or ""),
            "target_key": str(disposition_data.get("target_key") or ""),
        }
        trace.add_event(
            step,
            "tool_failure_disposition",
            json.dumps(failure_trace, ensure_ascii=False),
            tool_name=tool_name,
            success=outcome.failure_disposition
            in {
                "recoverable",
                "ordinary_failure",
            },
            data=failure_trace,
        )
    agent._print_json_block("Tool Outcome", outcome.to_dict())
    trace.add_event(step, "tool_outcome", str(outcome.to_dict()), tool_name=tool_name)
    if outcome.kind == "terminal_success":
        outcome = ToolOutcomeResolution(
            "allow_continue",
            "tool_observation_requires_agent_continuation",
            tool=outcome.tool or tool_name,
            status=outcome.status,
            failure_disposition=outcome.failure_disposition,
            metadata={**dict(outcome.metadata or {}), "previous_kind": outcome.kind},
        )

    return agent._apply_tool_outcome(task_state, outcome, trace, step)
