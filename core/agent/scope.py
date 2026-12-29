"""Resolve permissions for each tool batch and record the effective build contract."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

from core.agent.capabilities import (
    _apply_mixed_capability_runtime_projection,
    _surface_required_capabilities,
)
from core.agent.contracts import RunContext, ToolScope
from core.build_step_contract import build_step_contract_from_task_state
from core.capability_surface import build_capability_surface_summary
from core.initial_tool_surface import resolve_permission_tool_schemas
from core.tool_schema_scope import ToolScopeBudgetDecision, schema_tool_name
from tools.registry import get_local_tool_schemas

if TYPE_CHECKING:
    from core.loop import AgentLoop


def _record_contract(
    run: RunContext,
    step: int,
    capability_surface_summary: dict[str, Any],
    scoped_tool_names: list[str],
) -> None:
    metrics, task_state, trace = run.metrics, run.state, run.trace
    existing_contract = task_state.metadata.get("build_step_contract")
    build_contract_surface = dict(capability_surface_summary)
    build_contract_surface["effective_tools"] = list(scoped_tool_names)
    build_contract = (
        existing_contract
        if isinstance(existing_contract, dict) and existing_contract.get("steps")
        else build_step_contract_from_task_state(
            task_state,
            capability_surface=build_contract_surface,
        )
    )
    if build_contract:
        task_state.metadata["build_step_contract"] = build_contract
        task_state.metadata["build_step_contract_enabled"] = True
        task_state.metadata["build_step_contract_reason"] = str(
            build_contract.get("reason") or "mixed_capability_step_contract"
        )
        contract_resolved = bool(
            build_contract.get("all_steps_completed") or build_contract.get("all_steps_resolved")
        )
        should_record_contract = not (
            contract_resolved and task_state.metadata.get("build_step_contract_resolved_recorded")
        )
        if should_record_contract:
            contract_summary = {
                "enabled": True,
                **build_contract,
            }
            metrics.record_build_step_contract(contract_summary)
            trace.add_event(
                step,
                "build_step_contract",
                json.dumps(contract_summary, ensure_ascii=False),
                success=True,
            )
            if contract_resolved:
                task_state.metadata["build_step_contract_resolved_recorded"] = True


def resolve_scope(agent: AgentLoop, run: RunContext, step: int, *, reuse: bool) -> ToolScope:
    initial_surface, metrics, task_state, trace = run.surface, run.metrics, run.state, run.trace
    _apply_mixed_capability_runtime_projection(task_state)
    if reuse:
        # Execute an already-produced Initial ToolCall against the
        # exact surface that was visible when the model produced it.
        scoped_tool_schemas = list(initial_surface.schemas)
        pending_schema_names = tuple(initial_surface.tool_names)
        budget_decision = ToolScopeBudgetDecision(
            runtime_lane="agent_turn",
            before_count=len(pending_schema_names),
            after_count=len(pending_schema_names),
            removed_tool_names=(),
            kept_tool_names=pending_schema_names,
            reason="initial_agent_turn_structured_calls",
            metadata={"source": "registry_availability_permission"},
        )
    else:
        current_tool_schemas = get_local_tool_schemas()
        current_permission_tool_schemas = resolve_permission_tool_schemas(
            agent.tool_specs,
            current_tool_schemas,
            access_mode=initial_surface.access_mode,
        )
        scoped_tool_schemas = list(current_permission_tool_schemas)
        final_names = tuple(
            name for name in (schema_tool_name(schema) for schema in scoped_tool_schemas) if name
        )
        budget_decision = ToolScopeBudgetDecision(
            runtime_lane="agent_turn",
            before_count=len(final_names),
            after_count=len(final_names),
            removed_tool_names=(),
            kept_tool_names=final_names,
            reason="registry_availability_permission",
            metadata={
                "source": "registry_availability_permission",
                "surface_mode": "registry_availability_permission",
            },
        )
        task_state.metadata["continuation_tool_surface_resolution"] = {
            "source": "registry_availability_permission",
            "mode": "registry_availability_permission",
            "tool_names": list(final_names),
            "tool_count": len(final_names),
            "access_mode": initial_surface.access_mode,
        }
        surface_trace = dict(task_state.metadata["continuation_tool_surface_resolution"])
        trace.add_event(
            step,
            "continuation_tool_surface_resolved",
            json.dumps(surface_trace, ensure_ascii=False),
            success=True,
            data=surface_trace,
        )
    trace.add_event(
        step,
        "tool_scope_budget",
        json.dumps(budget_decision.to_dict(), ensure_ascii=False),
    )
    scoped_tool_names = [schema_tool_name(schema) for schema in scoped_tool_schemas]
    capability_surface_summary = build_capability_surface_summary(
        runtime_lane=str(task_state.metadata.get("runtime_lane") or ""),
        lane_profile=str(
            task_state.metadata.get("runtime_lane_profile") or task_state.metadata.get("lane_profile") or ""
        ),
        primary_capability=str(task_state.metadata.get("primary_capability") or ""),
        primary_tool=str(task_state.metadata.get("primary_tool") or ""),
        required_capabilities=_surface_required_capabilities(task_state),
        scoped_tool_names=scoped_tool_names,
    )
    task_state.metadata["capability_surface"] = capability_surface_summary
    metrics.record_capability_surface(capability_surface_summary)
    trace.add_event(
        step,
        "capability_surface",
        json.dumps(capability_surface_summary, ensure_ascii=False),
        success=True,
    )

    _record_contract(run, step, capability_surface_summary, scoped_tool_names)
    task_state.metadata["continuation_available_tool_names"] = list(scoped_tool_names)
    return ToolScope(scoped_tool_schemas, scoped_tool_names, capability_surface_summary, budget_decision)
