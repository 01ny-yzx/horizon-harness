"""Validate assistant prose and determine the observable result of a step."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

from core.agent.capabilities import _has_satisfied_local_file_read_evidence
from core.agent.contracts import AssistantTurn, RejectedTurn, RunContext
from core.agent_prose_validation import validate_agent_prose_candidate
from core.finalization_context_snapshot import (
    resolve_task_outcome_status_from_execution,
)
from core.finalization_path import (
    FinalAnswerPathDecision,
    record_final_answer_path_once,
)
from core.tool_outcome_resolution import ToolOutcomeResolution

if TYPE_CHECKING:
    from core.loop import AgentLoop
    from core.state import TaskState
    from core.trace import AgentTrace


def finish_rejected_turn(
    agent: AgentLoop, state: TaskState, trace: AgentTrace, step: int, turn: RejectedTurn
) -> str:
    """Stop this work item without making another model request."""
    state.is_finished = True
    state.outcome_status = "failed"
    record_final_answer_path_once(
        trace,
        step,
        FinalAnswerPathDecision(
            path="terminal_failure",
            trigger="model_output_invalid",
            outcome_kind="terminal_failure",
            fallback_reason=turn.error_code,
        ),
    )
    return agent._finish_with_trace(trace, state, turn.user_message)


def finish_prose(agent: AgentLoop, run: RunContext, step: int, turn: AssistantTurn) -> str | None:
    """Return None only for a rejected reply that needs another provider turn."""
    task_state, metrics, trace = run.state, run.metrics, run.trace
    agent._end_session_assistant_step(
        turn.assistant_id, finish=turn.finish_reason or "stop", provider_metadata=turn.provider_metadata
    )
    candidate_final_answer = turn.message.content or ""
    content_has_fake_tool_call = turn.has_raw_tool_text
    prose_validation = validate_agent_prose_candidate(candidate_final_answer)
    candidate_is_final = prose_validation.accepted
    display_candidate = (
        "[invalid assistant output omitted: unsupported tool-call markup]"
        if content_has_fake_tool_call
        else candidate_final_answer or "(empty)"
    )
    agent._print_block("Candidate Final Answer", display_candidate)

    if not candidate_is_final:
        trace.add_event(
            step,
            "candidate_rejected",
            json.dumps(
                {
                    "reason": prose_validation.reject_reason,
                    "raw_tool_text": prose_validation.raw_tool_text,
                    **dict(prose_validation.metadata or {}),
                },
                ensure_ascii=False,
            ),
            success=False,
        )
        terminal_invalid_output = agent._handle_invalid_agent_prose_candidate(
            task_state,
            validation=prose_validation,
        )
        if (
            prose_validation.raw_tool_text
            and int(task_state.metadata.get("agent_prose_rejection_count") or 0) == 1
        ):
            metrics.exceptional_repair_count += 1
        if terminal_invalid_output:
            invalid_outcome = ToolOutcomeResolution(
                "terminal_failure",
                "model_output_invalid",
                status="failed",
                metadata={
                    "error_code": "model_output_invalid",
                    "raw_tool_rejection_count": int(task_state.metadata.get("raw_tool_rejection_count") or 0),
                },
            )
            task_state.is_finished = True
            task_state.outcome_status = "failed"
            answer = agent._build_final_answer_from_terminal_outcome(
                task_state,
                invalid_outcome,
                trace,
                step,
                trigger="model_output_invalid",
            )
            return agent._finish_with_trace(trace, task_state, answer)

        return None

    task_state.metadata.pop("raw_tool_text_rejected", None)
    task_state.metadata.pop("raw_tool_text_rejected_names", None)
    if task_state.metadata.pop("active_output_violation", False):
        task_state.metadata["output_violation_recovered"] = True
    task_state.is_finished = True
    task_state.mark_step_completed("final_summary", "Assistant produced final answer.")
    task_state.mark_step_completed("summarize_result", "Assistant produced final answer.")
    task_state.outcome_status = resolve_task_outcome_status_from_execution(task_state)
    agent._print_block("Action", "finish")
    task_state.metadata["direct_agent_prose_adopted"] = True
    metrics.direct_agent_prose_adopted_count += 1
    direct_prose_trace = {
        "agent_continuation_output_type": "prose",
        "direct_agent_prose_adopted": True,
        "parsed_tool_call_count": 0,
        "task_outcome_status": task_state.outcome_status,
    }
    trace.add_event(
        step,
        "agent_continuation_result",
        json.dumps(direct_prose_trace, ensure_ascii=False),
        success=True,
        data=direct_prose_trace,
    )
    return agent._finish_with_trace(trace, task_state, candidate_final_answer)


def finish_step_limit(agent: AgentLoop, run: RunContext) -> str:
    task_state, trace = run.state, run.trace
    # An accepted prose candidate always returned from finish_prose.
    if _has_satisfied_local_file_read_evidence(task_state):
        trace.add_event(
            agent.max_steps,
            "terminal_finalization_recovery",
            json.dumps(
                {
                    "reason": "max_loop_recovered_by_satisfied_file_read",
                    "has_candidate": False,
                    "path": task_state.metadata.get("local_file_read_path")
                    or task_state.metadata.get("explore_file_read_path")
                    or "",
                },
                ensure_ascii=False,
            ),
            success=False,
        )
    answer = agent._finalize_terminal_reason_with_responder(
        task_state,
        trace,
        agent.max_steps,
        reason="The Agent reached the maximum loop count before the task was confirmed complete.",
        error_code="max_steps_exceeded",
    )
    return agent._finish_with_trace(trace, task_state, answer)
