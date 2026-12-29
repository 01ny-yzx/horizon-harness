"""Track capability requirements, completion evidence and runtime lane metadata."""

from __future__ import annotations

from typing import Any

from core.capability_surface import (
    is_mixed_capability,
    tool_priority_for_mixed_capabilities,
)
from core.initial_agent_turn import capability_for_tool_spec
from core.memory_mutation_policy import MEMORY_TOOLS
from core.path_grounding import compact_path_grounding
from core.runtime_lane import RuntimeLaneDecision
from core.state import TaskState
from core.structured_intent_access import structured_tool_plan
from core.tool_call_schema import ToolCallEnvelope
from core.tool_completion import tool_observation_satisfies_capability
from core.tool_execution_authorization import base_tool_name
from core.tool_observation import ToolObservation
from core.tool_schema_scope import schema_tool_name


def _stable_unique_strings(values: list[Any]) -> list[str]:
    result: list[str] = []
    seen: set[str] = set()
    for value in values:
        text = str(value or "").strip()
        if not text or text in seen:
            continue
        seen.add(text)
        result.append(text)
    return result


def _task_state_tool_plan(task_state: TaskState) -> dict[str, Any]:
    """Return the JSON-friendly tool plan written by capability routing."""

    metadata = task_state.metadata if isinstance(task_state.metadata, dict) else {}
    effective_plan = metadata.get("effective_tool_plan")
    if isinstance(effective_plan, dict) and effective_plan:
        return dict(effective_plan)
    return structured_tool_plan(task_state)


def _tool_call_is_in_scoped_surface(
    envelope: ToolCallEnvelope,
    scoped_tool_schemas: list[dict[str, Any]],
) -> bool:
    scoped_names = {schema_tool_name(schema) for schema in scoped_tool_schemas}
    call_names = {
        str(envelope.raw_name or "").strip(),
        str(envelope.tool_name or "").strip(),
        str(envelope.canonical_name or "").strip(),
        str(envelope.executable_name or "").strip(),
    }
    return bool({name for name in call_names if name}.intersection(scoped_names))


def _tool_call_build_step_index(task_state: TaskState, envelope: ToolCallEnvelope) -> int:
    contract = task_state.metadata.get("build_step_contract")
    if not isinstance(contract, dict):
        return 0
    call_id = str(envelope.provider_call_id or envelope.call_id or "")
    tool_name = str(envelope.executable_name or envelope.canonical_name or envelope.tool_name or "")
    for step in contract.get("steps") or []:
        if not isinstance(step, dict):
            continue
        step_call_id = str(step.get("call_id") or "")
        step_tool = str(step.get("chosen_tool_name") or step.get("tool_name") or "")
        if call_id and step_call_id == call_id and step_tool == tool_name:
            return int(step.get("index") or 0)
    return int(contract.get("current_step_index") or 0)


def _authoritative_required_capabilities(task_state: TaskState) -> list[str]:
    metadata = task_state.metadata if isinstance(task_state.metadata, dict) else {}
    for key in ("effective_required_capabilities", "required_capabilities"):
        values = metadata.get(key)
        if not isinstance(values, list):
            continue
        normalized = list(
            dict.fromkeys(str(item or "").strip() for item in values if str(item or "").strip())
        )
        if normalized:
            return normalized
    return []


def _surface_required_capabilities(task_state: TaskState) -> list[str]:
    profile = getattr(task_state, "task_profile", None)
    profile_required: list[str] = []
    if profile is not None and getattr(profile, "needs_document_load", False):
        profile_required.append("document_load")
    return list(dict.fromkeys([*_authoritative_required_capabilities(task_state), *profile_required]))


def _apply_mixed_capability_runtime_projection(task_state: TaskState) -> None:
    required_capabilities = _authoritative_required_capabilities(task_state)
    if not is_mixed_capability(required_capabilities):
        return
    metadata = task_state.metadata if isinstance(task_state.metadata, dict) else {}
    task_state.metadata = metadata
    metadata["mixed_capability_detected"] = True
    metadata["mixed_capability_reason"] = "mixed_capability_build_fallback"
    metadata["effective_runtime_lane"] = "build"
    metadata["effective_lane_profile"] = "build"
    metadata["effective_required_capabilities"] = list(required_capabilities)
    metadata["runtime_lane"] = "build"
    metadata["runtime_lane_profile"] = "build"
    metadata["runtime_lane_reason"] = "mixed_capability_build_fallback"
    plan = _task_state_tool_plan(task_state)
    tools = _tool_priority_for_mixed_capabilities(required_capabilities, plan)
    if tools:
        plan["tool_priority"] = tools
    plan["supporting_capabilities"] = list(required_capabilities)
    plan["runtime_lane"] = "build"
    plan["fallback_reason"] = "mixed_capability_build_fallback"
    metadata["effective_tool_plan"] = dict(plan)
    routing = (
        metadata.get("capability_routing") if isinstance(metadata.get("capability_routing"), dict) else {}
    )
    routing["tool_plan"] = dict(plan)
    routing["runtime_lane"] = "build"
    routing["lane_reason"] = "mixed_capability_build_fallback"
    metadata["capability_routing"] = routing


def _path_grounding_from_observation(observation: ToolObservation) -> dict[str, Any]:
    data = observation.data if isinstance(getattr(observation, "data", None), dict) else {}
    grounding = data.get("path_grounding")
    if not isinstance(grounding, dict):
        metadata = observation.metadata if isinstance(getattr(observation, "metadata", None), dict) else {}
        grounding = metadata.get("path_grounding")
    if not isinstance(grounding, dict):
        return {}
    summary = compact_path_grounding(grounding)
    if summary:
        summary["tool_name"] = str(getattr(observation, "tool_name", "") or "")
    return summary


def _tool_priority_for_mixed_capabilities(
    required_capabilities: list[str], plan: dict[str, Any]
) -> list[str]:
    tools: list[str] = []
    primary = str(plan.get("primary_tool") or "").strip()
    if primary and primary not in tools:
        tools.append(primary)
    for key in ("tool_priority", "supporting_tool_priority", "fallback_tool_priority"):
        for value in plan.get(key) or []:
            item = str(value or "").strip()
            if item and item not in tools:
                tools.append(item)
    return tool_priority_for_mixed_capabilities(required_capabilities, tools)


def _record_runtime_lane_metadata(task_state: TaskState, decision: RuntimeLaneDecision) -> None:
    metadata = task_state.metadata if isinstance(task_state.metadata, dict) else {}
    task_state.metadata = metadata
    metadata["runtime_lane"] = decision.lane.value
    metadata["runtime_lane_reason"] = decision.reason
    metadata["runtime_lane_tool_groups"] = list(decision.tool_groups)
    metadata["runtime_lane_allows_read"] = decision.allows_read
    metadata["runtime_lane_allows_write"] = decision.allows_write
    metadata["runtime_lane_allows_exec"] = decision.allows_exec
    metadata["runtime_lane_allows_network"] = decision.allows_network
    metadata["runtime_lane_access_mode"] = decision.access_mode
    metadata["runtime_lane_profile"] = str(decision.metadata.get("lane_profile") or decision.lane.value)
    metadata["runtime_lane_budget_profile"] = str(decision.metadata.get("budget_profile") or "")
    metadata["runtime_lane_primary_capability"] = str(decision.metadata.get("primary_capability") or "")
    metadata["runtime_lane_primary_tool"] = str(decision.metadata.get("primary_tool") or "")
    metadata["runtime_lane_tool_required"] = bool(decision.metadata.get("tool_required"))
    metadata["runtime_lane_side_effect_required"] = bool(decision.metadata.get("side_effect_required"))
    _record_runtime_effective_tool_requirement(task_state)


def _record_runtime_effective_tool_requirement(task_state: TaskState) -> None:
    if not _is_local_file_read_task(task_state):
        return
    metadata = task_state.metadata if isinstance(task_state.metadata, dict) else {}
    task_state.metadata = metadata
    plan = _task_state_tool_plan(task_state)
    metadata["tool_plan_primary_capability"] = str(plan.get("primary_capability") or "")
    metadata["tool_plan_primary_tool"] = str(plan.get("primary_tool") or "")
    metadata["tool_required_effective"] = True
    metadata["execution_mode_effective"] = "normal"
    metadata["runtime_consistency_note"] = (
        "file_read primary tool requires read observation even if structured intent reported text_only"
    )


def _is_local_file_read_task(task_state: TaskState) -> bool:
    metadata = getattr(task_state, "metadata", {})
    metadata = metadata if isinstance(metadata, dict) else {}
    plan = _task_state_tool_plan(task_state)
    primary_capability = (
        str(plan.get("primary_capability") or metadata.get("tool_plan_primary_capability") or "")
        .strip()
        .lower()
    )
    primary_tool = (
        str(plan.get("primary_tool") or metadata.get("tool_plan_primary_tool") or "")
        .strip()
        .rsplit(".", 1)[-1]
    )
    return primary_capability == "file_read" or primary_tool == "read_file"


def _is_memory_management_only_task(task_state: TaskState) -> bool:
    """Return whether a task performed only Memory search/read/mutation work."""

    metadata = task_state.metadata if isinstance(task_state.metadata, dict) else {}
    observed_tools: list[str] = []
    observations = metadata.get("completion_observations")
    for item in observations if isinstance(observations, list) else []:
        if not isinstance(item, dict):
            continue
        nested = item.get("observation")
        observation = nested if isinstance(nested, dict) else item
        tool_name = str(
            observation.get("tool") or observation.get("tool_name") or observation.get("canonical_name") or ""
        ).strip()
        if tool_name:
            observed_tools.append(base_tool_name(tool_name))
    if observed_tools:
        return all(tool_name in MEMORY_TOOLS for tool_name in observed_tools)
    return metadata.get("memory_tool_attempted") is True


def _record_successful_file_write_evidence(
    task_state: TaskState,
    *,
    tool_name: str,
    tool_call_id: str,
    data: dict[str, Any],
    success: bool,
    content_bytes: int = 0,
    content_hash: str = "",
    result_available: bool | None = None,
) -> dict[str, Any]:
    """Record neutral evidence for an actual successful local file write."""

    canonical_tool = base_tool_name(tool_name)
    if not success or canonical_tool not in {"write_file", "replace_in_file"}:
        return {}
    metadata = task_state.metadata if isinstance(task_state.metadata, dict) else {}
    task_state.metadata = metadata
    target = str(data.get("path") or data.get("output_path") or data.get("requested_path") or "").strip()
    try:
        written_bytes = int(data.get("bytes") or content_bytes or 0)
    except (TypeError, ValueError):
        written_bytes = 0
    resolved_content_hash = str(data.get("content_hash") or data.get("content_sha256") or content_hash or "")
    target_type = str(data.get("target_type") or "")
    call_id = str(tool_call_id or "")
    if (
        not call_id
        and str(metadata.get("file_write_tool") or "") == canonical_tool
        and str(metadata.get("file_write_path") or "") == target
    ):
        call_id = str(metadata.get("file_write_tool_call_id") or "")
    available = bool(result_available) if result_available is not None else bool(data or target)
    evidence = {
        "tool_name": canonical_tool,
        "tool_call_id": call_id,
        "path": target,
        "bytes": written_bytes,
        "content_hash": resolved_content_hash,
        "target_type": target_type,
    }
    metadata.update(
        {
            "file_write_satisfied": True,
            "file_write_tool": canonical_tool,
            "file_write_tool_call_id": call_id,
            "file_write_path": target,
            "file_write_bytes": written_bytes,
            "file_write_content_hash": resolved_content_hash,
            "file_write_target_type": target_type,
            "file_write_result_available": available,
        }
    )
    successful_writes = metadata.get("successful_file_write_observations")
    if not isinstance(successful_writes, list):
        successful_writes = []
    already_recorded = any(
        isinstance(item, dict)
        and (
            (call_id and str(item.get("tool_call_id") or "") == call_id)
            or (
                not call_id
                and str(item.get("tool_name") or "") == canonical_tool
                and str(item.get("path") or "") == target
                and str(item.get("content_hash") or "") == resolved_content_hash
            )
        )
        for item in successful_writes
    )
    if not already_recorded:
        successful_writes.append(evidence)
    metadata["successful_file_write_observations"] = successful_writes
    return evidence


def update_primary_capability_satisfied(
    task_state: TaskState,
    *,
    tool_name: str,
    tool_spec: Any,
    observation: ToolObservation,
    tool_call_id: str,
) -> dict[str, Any]:
    metadata = task_state.metadata if isinstance(task_state.metadata, dict) else {}
    task_state.metadata = metadata
    plan = _task_state_tool_plan(task_state)
    canonical_tool = base_tool_name(tool_name)
    observed_capability = capability_for_tool_spec(
        tool_spec,
        tool_name=canonical_tool,
    )
    primary_capability = str(
        plan.get("primary_capability")
        or metadata.get("primary_capability")
        or metadata.get("tool_plan_primary_capability")
        or ""
    ).strip()
    required_capabilities = [
        capability
        for capability in dict.fromkeys([primary_capability, *_surface_required_capabilities(task_state)])
        if capability
    ]
    previous_satisfied_capabilities = [
        str(value or "").strip()
        for value in metadata.get("satisfied_capabilities") or []
        if str(value or "").strip()
    ]
    previous_satisfied_capabilities = list(dict.fromkeys(previous_satisfied_capabilities))
    matched_required_capabilities = (
        [
            capability
            for capability in required_capabilities
            if tool_observation_satisfies_capability(
                required_capability=capability,
                tool_spec=tool_spec,
                observation=observation,
            )
        ]
        if observation.success is True
        else []
    )
    cumulative_satisfied_capabilities = list(
        dict.fromkeys(
            [
                *previous_satisfied_capabilities,
                *matched_required_capabilities,
            ]
        )
    )
    metadata["satisfied_capabilities"] = cumulative_satisfied_capabilities
    data = observation.data if isinstance(observation.data, dict) else {}
    tool_arguments = (
        observation.metadata.get("tool_arguments")
        if isinstance(observation.metadata, dict)
        and isinstance(observation.metadata.get("tool_arguments"), dict)
        else {}
    )
    target = str(
        observation.output_path
        or data.get("path")
        or data.get("source_path")
        or data.get("requested_path")
        or observation.url
        or data.get("url")
        or data.get("command")
        or tool_arguments.get("path")
        or tool_arguments.get("url")
        or tool_arguments.get("command")
        or ""
    ).strip()
    result_available = bool(
        observation.success is True
        and (
            data
            or observation.output_text
            or observation.content_ref
            or observation.output_path
            or observation.stdout
        )
    )
    primary_capability_matched = bool(
        primary_capability and primary_capability in matched_required_capabilities
    )
    primary_witness_updated = False

    if observation.success is True:
        observed_capabilities = metadata.get("observed_capabilities")
        if not isinstance(observed_capabilities, list):
            observed_capabilities = []
        if observed_capability and observed_capability not in observed_capabilities:
            observed_capabilities.append(observed_capability)
        metadata["observed_capabilities"] = observed_capabilities

        witnesses = metadata.get("capability_witnesses")
        if not isinstance(witnesses, dict):
            witnesses = {}
        witness = {
            "tool_name": canonical_tool,
            "tool_call_id": str(tool_call_id or ""),
            "target": target,
            "success": True,
            "result_available": result_available,
            "observed_capability": observed_capability,
        }
        for capability in dict.fromkeys([observed_capability, *matched_required_capabilities]):
            if capability:
                witnesses[capability] = dict(witness)
        metadata["capability_witnesses"] = witnesses

        if str(getattr(tool_spec, "kind", "") or "") == "file_write":
            _record_successful_file_write_evidence(
                task_state,
                tool_name=canonical_tool,
                tool_call_id=str(tool_call_id or ""),
                data=data,
                success=True,
                content_bytes=observation.content_bytes,
                content_hash=observation.content_sha256,
                result_available=result_available,
            )

    if primary_capability_matched:
        metadata.update(
            {
                "primary_capability_satisfied": True,
                "satisfied_capability": primary_capability,
                "satisfying_tool": canonical_tool,
                "satisfying_tool_call_id": str(tool_call_id or ""),
                "satisfying_target": target,
                "satisfying_observation_success": True,
                "capability_result_available": result_available,
            }
        )
        primary_witness_updated = True

    if observation.success is True and "file_read" in matched_required_capabilities:
        metadata["explore_file_read_satisfied"] = True
        metadata["explore_file_read_path"] = target
        metadata["explore_file_read_tool_call_id"] = str(tool_call_id or "")
        metadata["explore_file_read_content_available"] = result_available
        metadata["local_file_read_satisfied"] = True
        metadata["local_file_read_path"] = target
        metadata["local_file_read_tool_call_id"] = str(tool_call_id or "")
        metadata["local_file_read_content_available"] = result_available
        metadata["tool_required_effective"] = True
        metadata["execution_mode_effective"] = "normal"
    return {
        "observation_success": observation.success is True,
        "observed_capability": observed_capability,
        "matched_required_capabilities": matched_required_capabilities,
        "primary_capability": primary_capability,
        "primary_capability_matched": primary_capability_matched,
        "cumulative_satisfied_capabilities": cumulative_satisfied_capabilities,
        "pending_required_capabilities": [
            capability
            for capability in required_capabilities
            if capability not in cumulative_satisfied_capabilities
        ],
        "primary_witness_updated": primary_witness_updated,
        "target": target,
        "result_available": result_available,
        "tool_name": canonical_tool,
        "tool_call_id": str(tool_call_id or ""),
    }


def _has_satisfied_local_file_read_evidence(task_state: TaskState) -> bool:
    metadata = task_state.metadata if isinstance(task_state.metadata, dict) else {}
    satisfied = (
        metadata.get("local_file_read_satisfied") is True
        or metadata.get("explore_file_read_satisfied") is True
    )
    content_available = (
        metadata.get("local_file_read_content_available") is True
        or metadata.get("explore_file_read_content_available") is True
    )
    satisfying_tool = str(metadata.get("satisfying_tool") or "").strip()
    observation_success = metadata.get("satisfying_observation_success") is True
    return bool(satisfied and content_available and satisfying_tool and observation_success)
