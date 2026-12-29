"""Agent entry points, runtime resources and execution boundaries."""

from __future__ import annotations

import json
import sys
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any

from config.settings import settings
from core.agent.batch import run_tool_batch
from core.agent.capabilities import (
    _is_memory_management_only_task,
    _stable_unique_strings,
    _task_state_tool_plan,
)
from core.agent.capabilities import (
    _path_grounding_from_observation as _path_grounding_from_observation,
)
from core.agent.capabilities import (
    update_primary_capability_satisfied as update_primary_capability_satisfied,
)
from core.agent.continuation import next_turn
from core.agent.contracts import AppliedToolOutcome, RejectedTurn
from core.agent.dispatch import dispatch_tool
from core.agent.effects import record_side_effects
from core.agent.initial import start_request
from core.agent.prompts import (
    _model_context_tokens,
    _model_input_tokens,
    _model_output_tokens,
    _reserved_output_tokens,
)
from core.agent.responses import finish_prose, finish_rejected_turn, finish_step_limit
from core.agent.retry import (
    _execute_initial_agent_turn_with_retry as _execute_initial_agent_turn_with_retry,
)
from core.agent.simple_chat import run_simple_chat
from core.agent.terminal import (
    emergency_answer,
    record_snapshot_reuse,
    render_terminal_answer,
)
from core.agent_prose_validation import AgentProseValidation
from core.browser_policy import BrowserPolicy
from core.context_budget import (
    ContextBudgetDecision,
    estimate_request_tokens,
)
from core.context_fusion import ContextFusionEngine
from core.document_store import DocumentStore
from core.exact_tool_call_loop_guard import (
    ExactToolCallLoopState,
)
from core.execution_boundary import _browser_guard as _boundary_browser_guard
from core.execution_boundary import (
    _file_tool_raw_path_guard as _boundary_file_tool_raw_path_guard,
)
from core.execution_boundary import (
    _file_write_deny_only_preflight as _boundary_file_write_deny_only_preflight,
)
from core.execution_boundary import _sandbox_guard as _boundary_sandbox_guard
from core.execution_boundary import (
    _sanitize_write_file_arguments as _boundary_sanitize_write_file_arguments,
)
from core.finalization_context_budget import (
    FinalizationContextBudgetDecision,
    apply_finalization_context_budget,
)
from core.finalization_context_snapshot import (
    FinalizationContextSnapshot,
    build_finalization_context_snapshot,
    finalization_snapshot_trace_summary,
)
from core.horizon_system_context import (
    build_horizon_system_context_registry,
    effective_instruction_paths,
)
from core.instruction_context import resolve_nearby_instruction_context
from core.llm_call_profile import resolve_llm_call_options
from core.mcp_registry import MCPRegistry
from core.mcp_runtime import MCPRuntimeStatus, build_mcp_runtime
from core.memory import AgentTurnSessionContext, Memory
from core.path_grounding import build_path_context
from core.persistent_memory import PersistentMemory, utc_now
from core.rag import RAGEngine
from core.runtime_metrics import RuntimeMetrics
from core.session import SessionInfo, SessionWorkspaceMismatchError
from core.session_compaction import SessionCompaction
from core.session_context_epoch import SessionContextEpoch
from core.session_event import SessionEventPublisher
from core.session_history import SessionHistory
from core.session_input import SessionInputService
from core.session_message import create_session_message_id, create_text_id
from core.session_message_updater import (
    STEP_ENDED,
    STEP_FAILED,
    STEP_STARTED,
    SYNTHETIC,
    TEXT_ENDED,
    TEXT_STARTED,
    TOOL_CALLED,
    TOOL_FAILED,
    TOOL_INPUT_ENDED,
    TOOL_INPUT_STARTED,
    TOOL_SUCCESS,
)
from core.session_runtime_projection import project_session_history
from core.session_store import SessionStore
from core.state import TaskState, normalize_task_outcome
from core.structured_intent_access import structured_validation_required
from core.tool_call_schema import (
    ToolCallEnvelope,
    ToolCallSource,
    normalize_tool_call_envelope,
)
from core.tool_completion import record_completion_observation
from core.tool_execution_authorization import base_tool_name
from core.tool_observation import (
    ToolObservation,
    is_recoverable_observation,
    make_blocked_observation,
    make_skipped_observation,
    observation_summary,
    observation_to_cache_snapshot,
    observation_to_legacy_dict,
    observation_to_model_message_json,
)
from core.tool_outcome_resolution import ToolOutcomeResolution
from core.trace import AgentTrace
from core.workspace import WorkspaceContext, WorkspaceManager
from core.workspace_runtime import set_current_workspace
from tools.registry import (
    get_local_tool_registry,
    get_local_tool_specs,
)

ToolFunction = Callable[..., dict[str, Any]]
RETIRED_EXECUTION_TOOL_IDENTIFIERS = frozenset(
    {
        "run_python_code",
        "run_python_file",
        "run_python_in_sandbox",
        "run_python_file_in_sandbox",
        "run_shell_in_sandbox",
        "run_command",
    }
)


def _requested_retired_execution_tools(task_profile: Any, callable_tool_names: set[str]) -> list[str]:
    """Return structured retired tool requests that are not callable."""

    requested = getattr(task_profile, "requested_tool_names", []) if task_profile is not None else []
    return [
        name
        for name in _stable_unique_strings(requested if isinstance(requested, list) else [])
        if name in RETIRED_EXECUTION_TOOL_IDENTIFIERS and name not in callable_tool_names
    ]


def _compact_summary(text: str, limit: int = 500) -> str:
    """Return a one-line task summary safe for task history."""

    return " ".join(str(text or "").split())[:limit]


def consume_pending_initial_agent_message(pending_message: Any | None) -> tuple[Any | None, None, bool]:
    """Consume a structured initial-turn message exactly once before any new LLM call."""

    if pending_message is None:
        return None, None, False
    return pending_message, None, True


def _status_from_registry(mcp_registry: MCPRegistry) -> MCPRuntimeStatus:
    tools = list(mcp_registry.tools.values())
    enabled_tools = [tool for tool in tools if tool.enabled]
    return MCPRuntimeStatus(
        enabled=bool(tools),
        config_path="injected",
        servers_total=len(mcp_registry.servers),
        servers_enabled=len([server for server in mcp_registry.servers.values() if server.enabled]),
        tools_total=len(tools),
        tools_enabled=len(enabled_tools),
        tools_disabled=len(tools) - len(enabled_tools),
        tool_names=[tool.qualified_name for tool in enabled_tools],
    )


def _session_tool_call_fields(tool_call: Any) -> tuple[str, str, str]:
    """Return stable structured ToolCall identity without provider objects."""

    call_id = str(tool_call.get("id") if isinstance(tool_call, dict) else getattr(tool_call, "id", "") or "")
    function = (
        tool_call.get("function") if isinstance(tool_call, dict) else getattr(tool_call, "function", None)
    )
    if isinstance(function, dict):
        name = str(function.get("name") or "")
        arguments = str(function.get("arguments") or "")
    else:
        name = str(getattr(function, "name", "") or "")
        arguments = str(getattr(function, "arguments", "") or "")
    return call_id, name, arguments


class AgentLoop:
    """Coordinate synchronous work and durable sessions through the same turn pipeline."""

    @property
    def model_name(self):
        config = getattr(getattr(self, "llm", None), "config", None)
        return getattr(config, "model", settings.llm_model)

    @property
    def model_provider(self):
        config = getattr(getattr(self, "llm", None), "config", None)
        return getattr(config, "provider", settings.llm_provider)

    def __init__(
        self,
        llm: Any,
        memory: Memory,
        max_steps: int = 12,
        max_consecutive_failures: int = 3,
        user_id: str | None = None,
        project_id: str | None = None,
        mcp_registry: MCPRegistry | None = None,
        mcp_runtime_status: MCPRuntimeStatus | None = None,
        session_id: str | None = None,
    ) -> None:
        self.llm = llm
        self.memory = memory
        self.max_steps = max_steps
        self.max_consecutive_failures = max_consecutive_failures
        self.session_id = str(session_id or "")
        self.debug_mode = settings.debug_mode
        self.workspace_manager = WorkspaceManager()
        self._session_info: SessionInfo | None = None
        self.session_store: SessionStore | None = None
        self.session_events: SessionEventPublisher | None = None
        self.session_inputs: SessionInputService | None = None
        self.session_context_epoch: SessionContextEpoch | None = None
        self.session_compaction: SessionCompaction | None = None
        self.system_context_registry: Any | None = None
        self._session_turn_promotion: str | None = None
        self._session_cancelled: threading.Event | None = None
        self._session_projected_tool_calls: set[tuple[str, str]] = set()
        self._session_last_provider_text = ""
        if self.session_id:
            session_store = SessionStore(database_path=self.workspace_manager.database_path)
            session = session_store.get(self.session_id)
            requested_user = self.workspace_manager.sanitize_id(user_id, session.user_id)
            requested_project = self.workspace_manager.sanitize_id(
                project_id,
                session.project_id,
            )
            requested_workspace = f"{requested_user}/{requested_project}"
            if (
                requested_user != session.user_id
                or requested_project != session.project_id
                or requested_workspace != session.workspace_id
            ):
                raise SessionWorkspaceMismatchError(
                    "Session-bound Agent workspace does not match the durable Session identity."
                )
            self._session_info = session
            self.session_store = session_store
            self.session_events = SessionEventPublisher(database=session_store.database)
            self.session_inputs = SessionInputService(database=session_store.database)
            self.workspace = self.workspace_manager.get_context(
                session.user_id,
                session.project_id,
            )
            if self.workspace.workspace_id != session.workspace_id:
                raise SessionWorkspaceMismatchError(
                    "Resolved runtime workspace does not match the durable Session identity."
                )
        else:
            self.workspace = self.workspace_manager.get_context(user_id, project_id)
        set_current_workspace(self.workspace)
        self.persistent_memory = PersistentMemory(
            database_path=self.workspace.database_path,
            user_id=self.workspace.user_id,
            project_id=self.workspace.project_id,
        )
        if self._session_info is not None and self.session_store is not None:
            self.session_context_epoch = SessionContextEpoch(
                database=self.session_store.database,
                events=self.session_events,
            )
            self.session_compaction = SessionCompaction(
                self.llm,
                self.session_events,
                auto=bool(settings.session_compaction_auto),
                buffer_tokens=settings.session_compaction_buffer_tokens,
                keep_tokens=settings.session_compaction_keep_tokens,
            )
            self.system_context_registry = build_horizon_system_context_registry(
                self._session_info,
                self.persistent_memory,
            )
        self.document_store = DocumentStore(document_dir=self.workspace.document_dir)
        self.rag_engine = RAGEngine(self.document_store)
        self.context_fusion = ContextFusionEngine()
        if mcp_registry is None:
            self.mcp_registry, self.mcp_runtime_status = build_mcp_runtime()
        else:
            self.mcp_registry = mcp_registry
            self.mcp_runtime_status = mcp_runtime_status or _status_from_registry(mcp_registry)
        # MCP runtime is retained for status and future activation.
        # The active Agent tool catalog remains local-only.
        self.tools: dict[str, ToolFunction] = get_local_tool_registry()
        self.tool_specs = get_local_tool_specs()
        self.browser_policy = BrowserPolicy()
        self._runtime_metrics: RuntimeMetrics | None = None
        self.last_trace_id = ""
        self.last_trace_path = ""
        self.last_trace_latest_path = ""
        self.last_trace_save_error = ""
        self._last_request_guidance_fingerprint = ""

    def _publish_session_event(self, event_type: str, **data: Any) -> None:
        """Publish one event only when this Agent owns a durable Session."""

        session_events = getattr(self, "session_events", None)
        session_info = getattr(self, "_session_info", None)
        if session_events is None or session_info is None:
            return
        session_events.publish(
            aggregate_id=session_info.id,
            event_type=event_type,
            data={"session_id": session_info.id, **data},
        )

    def _start_session_assistant_step(self) -> str:
        if getattr(self, "session_events", None) is None:
            return ""
        message_id = create_session_message_id()
        self._publish_session_event(
            STEP_STARTED,
            assistant_message_id=message_id,
            provider=self.model_provider,
            model=self.model_name,
        )
        return message_id

    def _record_session_assistant_output(
        self,
        assistant_message_id: str,
        assistant_message: Any,
    ) -> None:
        """Project complete provider text and structured ToolCall boundaries."""

        if not assistant_message_id or getattr(self, "session_events", None) is None:
            return
        content = str(getattr(assistant_message, "content", "") or "")
        if isinstance(assistant_message, dict):
            content = str(assistant_message.get("content") or "")
        if content:
            self._session_last_provider_text = content
            text_id = create_text_id()
            self._publish_session_event(
                TEXT_STARTED,
                assistant_message_id=assistant_message_id,
                text_id=text_id,
            )
            self._publish_session_event(
                TEXT_ENDED,
                assistant_message_id=assistant_message_id,
                text_id=text_id,
                text=content,
            )
        tool_calls = (
            assistant_message.get("tool_calls")
            if isinstance(assistant_message, dict)
            else getattr(assistant_message, "tool_calls", None)
        ) or []
        for tool_call in tool_calls:
            call_id, name, raw_arguments = _session_tool_call_fields(tool_call)
            if not call_id or not name:
                continue
            self._publish_session_event(
                TOOL_INPUT_STARTED,
                assistant_message_id=assistant_message_id,
                call_id=call_id,
                name=name,
            )
            self._publish_session_event(
                TOOL_INPUT_ENDED,
                assistant_message_id=assistant_message_id,
                call_id=call_id,
                text=raw_arguments,
            )
            self._session_projected_tool_calls.add((assistant_message_id, call_id))

    def _end_session_assistant_step(
        self,
        assistant_message_id: str,
        *,
        finish: str = "stop",
        provider_metadata: dict[str, Any] | None = None,
    ) -> None:
        if not assistant_message_id:
            return
        self._publish_session_event(
            STEP_ENDED,
            assistant_message_id=assistant_message_id,
            finish=finish or "stop",
            provider_metadata=dict(provider_metadata or {}),
        )

    def _fail_session_assistant_step(
        self,
        assistant_message_id: str,
        *,
        error: str,
        error_code: str,
    ) -> None:
        if not assistant_message_id:
            return
        self._publish_session_event(
            STEP_FAILED,
            assistant_message_id=assistant_message_id,
            error=error,
            error_code=error_code,
        )

    def _mark_session_tool_called(
        self,
        envelope: ToolCallEnvelope,
        arguments: dict[str, Any],
    ) -> None:
        assistant_message_id = str(envelope.metadata.get("session_assistant_message_id") or "")
        call_id = str(envelope.provider_call_id or envelope.call_id or "")
        if (
            not assistant_message_id
            or (assistant_message_id, call_id) not in self._session_projected_tool_calls
            or envelope.metadata.get("session_tool_called")
        ):
            return
        self._publish_session_event(
            TOOL_CALLED,
            assistant_message_id=assistant_message_id,
            call_id=call_id,
            name=str(envelope.executable_name or envelope.tool_name or ""),
            input=dict(arguments),
        )
        envelope.metadata["session_tool_called"] = True

    def _settle_session_tool(
        self,
        assistant_message_id: str,
        call_id: str,
        observation: ToolObservation,
    ) -> None:
        if (
            not assistant_message_id
            or not call_id
            or (assistant_message_id, call_id) not in self._session_projected_tool_calls
        ):
            return
        self._publish_session_event(
            TOOL_SUCCESS if observation.success else TOOL_FAILED,
            assistant_message_id=assistant_message_id,
            call_id=call_id,
            observation=observation_to_cache_snapshot(observation),
        )
        self._session_projected_tool_calls.discard((assistant_message_id, call_id))

    def _assert_session_workspace_request(
        self,
        *,
        user_id: str | None,
        project_id: str | None,
    ) -> None:
        """Reject a workspace identity that differs from the durable Session."""

        session = self._session_info
        if session is None:
            return
        if (
            self.workspace.user_id != session.user_id
            or self.workspace.project_id != session.project_id
            or self.workspace.workspace_id != session.workspace_id
        ):
            raise SessionWorkspaceMismatchError(
                "Agent runtime workspace no longer matches the durable Session identity."
            )
        requested_user = self.workspace_manager.sanitize_id(user_id, session.user_id)
        requested_project = self.workspace_manager.sanitize_id(
            project_id,
            session.project_id,
        )
        requested_workspace = f"{requested_user}/{requested_project}"
        if (
            requested_user != session.user_id
            or requested_project != session.project_id
            or requested_workspace != session.workspace_id
        ):
            raise SessionWorkspaceMismatchError(
                "Session-bound Agent cannot use a different workspace without "
                "an explicit durable Session move."
            )

    def _session_workspace_tool_block(
        self,
        envelope: ToolCallEnvelope,
        arguments: dict[str, Any],
    ) -> ToolObservation | None:
        """Block cross-workspace switching before the tool mutates runtime state."""

        session = self._session_info
        if session is None:
            return None
        requested_user = self.workspace_manager.sanitize_id(
            str(arguments.get("user_id") or ""),
            session.user_id,
        )
        requested_project = self.workspace_manager.sanitize_id(
            str(arguments.get("project_id") or ""),
            session.project_id,
        )
        requested_workspace = f"{requested_user}/{requested_project}"
        if (
            requested_user == session.user_id
            and requested_project == session.project_id
            and requested_workspace == session.workspace_id
        ):
            return None
        return make_blocked_observation(
            envelope,
            reason="session_workspace_mismatch",
            error=(
                "Session-bound Agent cannot switch to a different workspace "
                "without an explicit durable Session move."
            ),
            data={
                "code": "session_workspace_mismatch",
                "session_id": session.id,
                "expected_workspace_id": session.workspace_id,
                "requested_workspace_id": requested_workspace,
                "real_execution": False,
                "tool_executed": False,
                "stopped_before_execution": True,
            },
        )

    def run(self, user_input: str, user_id: str | None = None, project_id: str | None = None) -> str:
        """Run only the legacy non-Session synchronous Agent path."""

        if self._session_info is None:
            return self._run_request(user_input, user_id=user_id, project_id=project_id)
        self._assert_session_workspace_request(user_id=user_id, project_id=project_id)
        raise RuntimeError("Session-bound prompts must use SessionService.prompt(), not AgentLoop.run()")

    def _run_session_work_item(
        self,
        user_input: str,
        promotion: str | None,
        cancelled: threading.Event,
    ) -> str | None:
        self._session_work_item_outcome = None
        self._session_turn_promotion = promotion
        self._session_cancelled = cancelled
        try:
            from core.working_directory import working_directory_context

            with working_directory_context(self._session_info.directory):
                self._run_request(
                    user_input,
                    user_id=self.workspace.user_id,
                    project_id=self.workspace.project_id,
                )
            return self._session_work_item_outcome
        finally:
            self._session_turn_promotion = None
            self._session_cancelled = None

    def _check_session_interrupted(self) -> None:
        if self._session_cancelled is not None and self._session_cancelled.is_set():
            raise InterruptedError("Session execution interrupted at a cooperative boundary")

    def _prepare_provider_session_context(
        self,
        task_id: str,
        user_input: str,
        *,
        promote: bool = True,
    ) -> AgentTurnSessionContext:
        """Promote, reload, and project durable history for one Provider turn."""

        if (
            self._session_info is None
            or self.session_inputs is None
            or self.session_events is None
            or self.session_store is None
            or self.session_context_epoch is None
            or self.system_context_registry is None
        ):
            return self.memory.get_agent_turn_context(
                task_id,
                user_input,
                include_previous_dialogue=True,
            )
        self._check_session_interrupted()
        initialized = None
        if promote:
            initialized = self.session_context_epoch.initialize(
                self._session_info.id,
                self.system_context_registry.load,
            )
            cutoff = self.session_events.latest_sequence(self._session_info.id)
            if self._session_turn_promotion == "queue":
                self.session_inputs.promote_next_queued(self._session_info.id)
            self.session_inputs.promote_steers(
                self._session_info.id,
                cutoff,
            )
            self._session_turn_promotion = "steer"
        epoch = initialized or self.session_context_epoch.prepare(
            self._session_info.id,
            self.system_context_registry.load,
        )
        durable = project_session_history(
            SessionHistory(database=self.session_store.database).load_for_runner(
                self._session_info.id,
                epoch.baseline_seq,
            )
        )
        overlay = self.memory.get_runtime_overlay_messages(task_id)
        projected = [*overlay, *durable]
        current_user_count = sum(
            1
            for message in durable
            if message.get("role") == "user" and str(message.get("content") or "") == str(user_input or "")
        )
        history = [
            message
            for message in durable
            if not (
                message.get("role") == "user" and str(message.get("content") or "") == str(user_input or "")
            )
        ]
        return AgentTurnSessionContext(
            messages=projected,
            history_message_count=len(history),
            history_chars=sum(len(str(item.get("content") or "")) for item in history),
            compacted=False,
            current_user_count=current_user_count,
            system_context_messages=(
                (
                    {
                        "role": "system",
                        "content": epoch.baseline,
                        "metadata": {
                            "note_type": "session_system_context_baseline",
                        },
                    },
                )
                if epoch.baseline
                else ()
            ),
            system_context_baseline_seq=epoch.baseline_seq,
            effective_instruction_paths=effective_instruction_paths(epoch.snapshot.to_dict()),
            system_context_source_keys=tuple(sorted(epoch.snapshot.sources)),
        )

    def _compact_session_request_if_needed(
        self,
        session_context: AgentTurnSessionContext,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        options: Any,
        *,
        overflow: bool = False,
    ) -> bool:
        if self._session_info is None or self.session_store is None or self.session_compaction is None:
            return False
        entries = SessionHistory(database=self.session_store.database).entries_for_runner(
            self._session_info.id,
            session_context.system_context_baseline_seq,
        )
        common = {
            "model_context_tokens": _model_context_tokens(self.llm),
            "model_input_tokens": _model_input_tokens(self.llm),
            "model_output_tokens": _model_output_tokens(self.llm),
            "requested_output_tokens": _reserved_output_tokens(self.llm, options),
        }
        if overflow:
            return self.session_compaction.compact_after_overflow(
                self._session_info.id,
                entries,
                **common,
            )
        return self.session_compaction.compact_if_needed(
            self._session_info.id,
            entries,
            request_messages=messages,
            tools=tools,
            **common,
        )

    def _stabilize_session_provider_request(
        self,
        session_context: AgentTurnSessionContext,
        messages: list[dict[str, Any]],
        artifact: Any,
        *,
        task_id: str,
        user_input: str,
        tools: list[dict[str, Any]],
        options: Any,
        rebuild: Callable[[AgentTurnSessionContext], tuple[list[dict[str, Any]], Any]],
    ) -> tuple[AgentTurnSessionContext, list[dict[str, Any]], Any, int]:
        """Repeat durable compaction and rebuild until no further progress is possible."""

        compacted = 0
        while True:
            before = (
                SessionHistory(database=self.session_store.database).latest_compaction(self._session_info.id)
                if self._session_info is not None and self.session_store is not None
                else None
            )
            if not self._compact_session_request_if_needed(
                session_context,
                messages,
                tools,
                options,
            ):
                break
            after = SessionHistory(database=self.session_store.database).latest_compaction(
                self._session_info.id
            )
            if after is None or (before is not None and after.seq <= before.seq):
                break
            compacted += 1
            session_context = self._prepare_provider_session_context(
                task_id,
                user_input,
                promote=False,
            )
            messages, artifact = rebuild(session_context)
        return session_context, messages, artifact, compacted

    @staticmethod
    def _session_budget_decision(
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        *,
        runtime_lane: str,
        compacted: bool,
    ) -> ContextBudgetDecision:
        message_chars = sum(len(str(item.get("content") or "")) for item in messages)
        tool_chars = len(json.dumps(tools, ensure_ascii=False, default=str))
        estimated = estimate_request_tokens(messages, tools)
        return ContextBudgetDecision(
            enabled=True,
            action="compact" if compacted else "keep",
            reason=("durable_session_compaction" if compacted else "durable_session_history_within_budget"),
            runtime_lane=runtime_lane,
            original_chars=message_chars + tool_chars,
            final_chars=message_chars + tool_chars,
            saved_chars=0,
            original_message_count=len(messages),
            final_message_count=len(messages),
            tool_schema_chars=tool_chars,
            compacted_message_count=0,
            pruned_tool_message_count=0,
            original_estimated_tokens=estimated,
            final_estimated_tokens=estimated,
            pressure_detected=compacted,
        )

    def _run_request(
        self,
        user_input: str,
        user_id: str | None = None,
        project_id: str | None = None,
    ) -> str:
        """Run one work item. SessionRunner owns queue admission and promotion."""
        root, metrics = self._prepare_request(user_id, project_id)
        started = start_request(self, user_input, root, metrics, settings.agent_access_mode)
        if isinstance(started, str):
            return started
        run, pending = started
        for step in range(1, self.max_steps + 1):
            turn = next_turn(self, run, step, pending)
            pending = None
            if isinstance(turn, RejectedTurn):
                return finish_rejected_turn(self, run.state, run.trace, step, turn)
            if turn.message.tool_calls:
                answer = run_tool_batch(self, run, step, turn)
            else:
                answer = finish_prose(self, run, step, turn)
            if answer is not None:
                return answer
        return finish_step_limit(self, run)

    def _prepare_request(self, user_id: str | None, project_id: str | None) -> tuple[Path, RuntimeMetrics]:
        if self._session_info is not None:
            self._assert_session_workspace_request(user_id=user_id, project_id=project_id)
        self._session_last_provider_text = ""
        self.last_trace_id = ""
        self.last_trace_path = ""
        self.last_trace_latest_path = ""
        self.last_trace_save_error = ""
        if self._session_info is None and (user_id is not None or project_id is not None):
            self._bind_workspace(
                self.workspace_manager.get_context(
                    user_id or self.workspace.user_id,
                    project_id or self.workspace.project_id,
                )
            )
        set_current_workspace(self.workspace)
        path_context = build_path_context(
            user_id=self.workspace.user_id,
            project_id=self.workspace.project_id,
            project_root=(Path(self._session_info.directory) if self._session_info is not None else None),
        )
        metrics = RuntimeMetrics()
        metrics.record_model_limits(getattr(self.llm, "config", None))
        self._runtime_metrics = metrics
        return path_context.project_root, metrics

    def _bind_workspace(self, workspace: WorkspaceContext) -> None:
        """Rebind all per-workspace stores together when switching a legacy runtime."""
        self.workspace = workspace
        self.persistent_memory = PersistentMemory(
            database_path=self.workspace.database_path,
            user_id=self.workspace.user_id,
            project_id=self.workspace.project_id,
        )
        self.document_store = DocumentStore(document_dir=self.workspace.document_dir)
        self.rag_engine = RAGEngine(self.document_store)

    def _run_simple_fast_path(
        self,
        user_input: str,
        task_state: TaskState,
        trace: AgentTrace,
        metrics: RuntimeMetrics,
        *,
        project_root: Path,
    ) -> str:
        """Run one lightweight chat-only model call with no tools."""

        return run_simple_chat(self, user_input, task_state, trace, metrics, project_root=project_root)

    def _apply_tool_outcome(
        self,
        task_state: TaskState,
        outcome: ToolOutcomeResolution,
        trace: AgentTrace,
        step: int,
    ) -> AppliedToolOutcome:
        """Apply deterministic tool outcome decisions after state was updated."""

        current = outcome

        if current.kind == "terminal_policy_blocked":
            task_state.outcome_status = "blocked"
            task_state.is_finished = True
            task_state.mark_step_completed("final_summary", "Tool outcome resolved to policy blocked.")
            final_answer = self._build_final_answer_from_terminal_outcome(task_state, current, trace, step)
            return AppliedToolOutcome(True, final_answer, current.kind)
        if current.kind == "terminal_failure":
            task_state.outcome_status = "failed"
            task_state.is_finished = True
            task_state.mark_step_completed("final_summary", "Tool outcome resolved to terminal failure.")
            final_answer = self._build_final_answer_from_terminal_outcome(task_state, current, trace, step)
            return AppliedToolOutcome(True, final_answer, current.kind)
        if current.kind == "terminal_success":
            task_state.outcome_status = "completed"
            task_state.is_finished = True
            task_state.mark_step_completed("file_output", "Tool outcome resolved to completed file output.")
            task_state.mark_step_completed(
                "write_output_file", "Tool outcome resolved to completed file output."
            )
            task_state.mark_step_completed("final_summary", "Tool outcome resolved to terminal success.")
            task_state.mark_step_completed("summarize_result", "Tool outcome resolved to terminal success.")
            trace.add_event(
                step, "terminal_success_applied", str(current.to_dict()), tool_name=current.tool, success=True
            )
            final_answer = self._build_final_answer_from_terminal_outcome(task_state, current, trace, step)
            return AppliedToolOutcome(True, final_answer, current.kind)
        return AppliedToolOutcome(False, kind=current.kind)

    def _skip_remaining_tool_calls_after_terminal(
        self,
        tool_calls: list[Any],
        *,
        terminal_kind: str,
        trace: AgentTrace,
        step: int,
        task_state: TaskState,
        assistant_message_id: str,
    ) -> None:
        """Write protocol-complete tool messages for calls skipped after terminal outcome."""

        for tool_call in tool_calls:
            tool_name = str(getattr(getattr(tool_call, "function", None), "name", "") or "")
            observation_envelope = make_skipped_observation(
                tool_call,
                reason="previous_tool_completed_task",
                terminal_kind=terminal_kind,
            )
            self._settle_session_tool(
                assistant_message_id,
                str(getattr(tool_call, "id", "") or ""),
                observation_envelope,
            )
            model_observation_json = observation_to_model_message_json(
                observation_envelope,
                runtime_lane=str(task_state.metadata.get("runtime_lane") or ""),
            )
            self.memory.add_tool_observation(
                tool_call_id=tool_call.id,
                tool_name=tool_name,
                observation_json=model_observation_json,
                task_id=task_state.task_id,
            )
            trace.add_event(
                step,
                "tool_call_skipped_after_terminal_outcome",
                observation_summary(observation_envelope),
                tool_name=tool_name,
                success=None,
            )

    def _adopt_terminal_file_read_finalization(
        self,
        trace: AgentTrace,
        task_state: TaskState,
        step: int,
        candidate_final_answer: str,
        *,
        completion: Any | None = None,
    ) -> str:
        """Finish a satisfied read_file task from a no-tool finalization candidate."""

        metadata = task_state.metadata if isinstance(task_state.metadata, dict) else {}
        path = str(metadata.get("local_file_read_path") or metadata.get("explore_file_read_path") or "")
        metadata["terminal_file_read_finalization_adopted"] = True
        metadata["terminal_file_read_finalization_adoption_reason"] = (
            "satisfied_read_file_observation_tools_disabled"
        )
        if completion is not None:
            metadata["terminal_file_read_completion_gate_status"] = getattr(completion, "status", "")
            metadata["terminal_file_read_completion_gate_reason"] = getattr(completion, "reason", "")
            metadata["terminal_file_read_completion_gate_missing"] = list(
                getattr(completion, "missing", ()) or ()
            )
        trace.add_event(
            step,
            "terminal_finalization_adoption",
            json.dumps(
                {
                    "mode": "satisfied_explore_file_read",
                    "reason": "satisfied_read_file_observation_tools_disabled",
                    "completion_status": getattr(completion, "status", "") if completion is not None else "",
                    "completion_reason": getattr(completion, "reason", "") if completion is not None else "",
                    "completion_missing": list(getattr(completion, "missing", ()) or ())
                    if completion is not None
                    else [],
                    "candidate_chars": len(candidate_final_answer),
                    "path": path,
                },
                ensure_ascii=False,
            ),
            success=True,
        )
        task_state.is_finished = True
        task_state.outcome_status = "completed"
        task_state.mark_step_completed(
            "final_summary", "Terminal file-read finalization adopted final answer."
        )
        task_state.mark_step_completed(
            "summarize_result", "Terminal file-read finalization adopted final answer."
        )
        self._print_block("Action", "finish")
        task_state.metadata["direct_agent_prose_adopted"] = True
        return self._finish_with_trace(trace, task_state, candidate_final_answer)

    def _build_final_answer_from_terminal_outcome(
        self,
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

        return render_terminal_answer(
            self,
            task_state,
            outcome,
            trace,
            step,
            trigger=trigger,
            snapshot=snapshot,
            budget_decision=budget_decision,
        )

    def _build_finalization_snapshot(
        self,
        *,
        task_state: TaskState,
        outcome: ToolOutcomeResolution | None,
        trace: AgentTrace,
        step: int,
        finalization_mode: str,
        finalization_reason: str,
    ) -> FinalizationContextSnapshot:
        """Build one task-local snapshot; recording happens after budgeting."""

        snapshot = build_finalization_context_snapshot(
            user_request=str(getattr(task_state, "user_goal", "") or ""),
            task_state=task_state,
            outcome=outcome,
            finalization_mode=finalization_mode,
            finalization_reason=finalization_reason,
        )
        task_state.outcome_status = str(snapshot.model_context.get("final_status") or "failed")
        return snapshot

    def _budget_and_record_finalization_snapshot(
        self,
        *,
        snapshot: FinalizationContextSnapshot,
        trace: AgentTrace,
        step: int,
        llm_options: Any,
    ) -> tuple[FinalizationContextSnapshot, FinalizationContextBudgetDecision]:
        """Apply the dedicated budget and record only identity-safe summaries."""

        budgeted, decision = apply_finalization_context_budget(
            snapshot,
            model_context_tokens=_model_context_tokens(self.llm),
            model_input_tokens=_model_input_tokens(self.llm),
            model_output_tokens=_model_output_tokens(self.llm),
            reserved_output_tokens=int(_reserved_output_tokens(self.llm, llm_options) or 1024),
        )
        snapshot_summary = finalization_snapshot_trace_summary(budgeted)
        trace.add_event(
            step,
            "finalization_context_snapshot",
            json.dumps(snapshot_summary, ensure_ascii=False),
            success=budgeted.coverage_complete,
            data=snapshot_summary,
        )
        trace_context = budgeted.trace_context
        observation_context_summary = {
            "raw_observation_count": int(trace_context.get("raw_observation_count") or 0),
            "observation_count": int(trace_context.get("observation_count") or 0),
            "duplicates_removed": int(trace_context.get("duplicates_removed") or 0),
            "call_ids": list(trace_context.get("represented_call_ids") or []),
            "expected_call_ids": list(trace_context.get("expected_call_ids") or []),
            "represented_call_ids": list(trace_context.get("represented_call_ids") or []),
            "missing_call_ids": list(trace_context.get("missing_call_ids") or []),
            "coverage_complete": budgeted.coverage_complete,
            "snapshot_hash": budgeted.snapshot_hash,
        }
        trace.add_event(
            step,
            "final_observation_context",
            json.dumps(observation_context_summary, ensure_ascii=False),
            success=budgeted.coverage_complete,
            data=observation_context_summary,
        )
        budget_summary = {
            **decision.to_dict(),
            "snapshot_hash": budgeted.snapshot_hash,
        }
        trace.add_event(
            step,
            "finalization_context_budget",
            json.dumps(budget_summary, ensure_ascii=False),
            success=decision.budget_satisfied,
            data=budget_summary,
        )
        metrics = self._runtime_metrics
        if metrics is not None:
            metrics.record_finalization_context_snapshot(snapshot_summary)
            metrics.record_finalization_context_budget(decision)
            metrics.record_final_observation_context(observation_context_summary)
            metrics.record_context_budget(decision)
        return budgeted, decision

    def _record_isolated_terminal_synthesis_output(
        self,
        *,
        trace: AgentTrace,
        step: int,
        snapshot: FinalizationContextSnapshot,
        accepted: bool,
        reject_reason: str,
        content_chars: int,
        tool_call_count: int,
        entered_normal_agent_flow: bool,
        fallback_consumer: str,
        provider_error: bool = False,
    ) -> None:
        """Record the terminal-only output boundary without output content."""

        payload = {
            "snapshot_hash": snapshot.snapshot_hash,
            "accepted": bool(accepted),
            "reject_reason": str(reject_reason or ""),
            "content_chars": int(content_chars or 0),
            "tool_call_count": int(tool_call_count or 0),
            "tools_disabled": True,
            "entered_normal_agent_flow": bool(entered_normal_agent_flow),
            "structured_call_registered": False,
            "observation_created": False,
            "repair_loop_started": False,
            "snapshot_rebuilt": False,
            "fallback_consumer": str(fallback_consumer or ""),
        }
        trace.add_event(
            step,
            "isolated_terminal_synthesis_output",
            json.dumps(payload, ensure_ascii=False),
            success=bool(accepted),
            data=payload,
        )
        metrics = self._runtime_metrics
        if metrics is not None:
            metrics.record_isolated_terminal_synthesis_output(
                accepted=bool(accepted),
                provider_error=bool(provider_error),
                fallback=bool(fallback_consumer),
            )

    def _finalize_invalid_isolated_terminal_synthesis(
        self,
        task_state: TaskState,
        trace: AgentTrace,
        step: int,
        *,
        snapshot: FinalizationContextSnapshot,
        budget_decision: FinalizationContextBudgetDecision | None,
        reject_reason: str,
        tool_call_count: int,
        content_chars: int,
    ) -> str:
        """Finalize an invalid terminal-only response without Agent repair."""

        if not isinstance(snapshot, FinalizationContextSnapshot):
            raise RuntimeError("finalization_context_snapshot_missing")
        if budget_decision is None:
            raise RuntimeError("finalization_context_budget_missing")
        outcome = ToolOutcomeResolution(
            "terminal_failure",
            "isolated_terminal_synthesis_invalid_output",
            status="failed",
            failure_disposition="ordinary_failure",
            metadata={
                "error_code": "isolated_terminal_synthesis_invalid_output",
                "reject_reason": str(reject_reason or ""),
                "tool_call_count": int(tool_call_count or 0),
                "content_chars": int(content_chars or 0),
            },
        )
        task_state.is_finished = True
        record_snapshot_reuse(
            self,
            snapshot=snapshot,
            trace=trace,
            step=step,
            original_consumer="agent_terminal_synthesis",
            next_consumer="terminal_responder",
        )
        return self._build_final_answer_from_terminal_outcome(
            task_state,
            outcome,
            trace,
            step,
            trigger="isolated_terminal_synthesis_invalid_output",
            snapshot=snapshot,
            budget_decision=budget_decision,
        )

    @staticmethod
    def _terminal_outcome_for_finalization_snapshot(
        snapshot: FinalizationContextSnapshot,
        *,
        reason: str,
    ) -> ToolOutcomeResolution:
        final_status = str(snapshot.model_context.get("final_status") or "failed")
        kind = (
            "terminal_success"
            if final_status == "completed"
            else "terminal_policy_blocked"
            if final_status == "blocked"
            else "terminal_failure"
        )
        return ToolOutcomeResolution(
            kind,
            reason,
            status=final_status,
            failure_disposition=(
                "none"
                if kind == "terminal_success"
                else "no_progress"
                if final_status == "stopped"
                else "ordinary_failure"
            ),
        )

    def _finish_with_trace(self, trace: AgentTrace, task_state: TaskState, final_answer: str) -> str:
        """Persist trace and optionally print a debug summary before returning."""

        self._session_work_item_outcome = task_state.finalize_outcome()
        if (
            getattr(self, "session_events", None) is not None
            and final_answer
            and final_answer != self._session_last_provider_text
        ):
            self._publish_session_event(
                SYNTHETIC,
                message_id=create_session_message_id(),
                text=final_answer,
            )
        self.memory.ensure_task_final_assistant_message(task_state.task_id, final_answer)
        self._save_task_history_after_task(task_state, final_answer)
        self.memory.save_task_intent_summary(task_state)
        trace.add_event(
            0,
            "final",
            (
                f"final_summary=final_answer_chars={len(final_answer)} "
                f"research_needed={task_state.task_type == 'research'} "
                f"search_queries={task_state.research_queries} "
                f"visited_urls={task_state.fetched_urls}"
            ),
            success=task_state.outcome_status == "completed",
        )
        metrics = self._runtime_metrics
        if metrics is not None:
            metrics_data = metrics.summary()
            trace.add_event(
                0,
                "runtime_metrics",
                json.dumps(metrics_data, ensure_ascii=False, separators=(",", ":")),
                success=True,
                data=metrics_data,
            )
        trace.complete(final_answer)
        self.last_trace_id = trace.task_id
        try:
            self.workspace_manager.ensure_workspace(self.workspace)
            expected_paths = trace.task_file_paths(self.workspace.trace_dir)
            self.last_trace_id = expected_paths.trace_id
            self.last_trace_path = str(expected_paths.trace_path)
            self.last_trace_latest_path = str(expected_paths.latest_trace_path)
            saved = trace.save_task_files(self.workspace.trace_dir)
            self.last_trace_id = saved.trace_id
            self.last_trace_path = str(saved.trace_path)
            self.last_trace_latest_path = str(saved.latest_trace_path)
            self.last_trace_save_error = ""
        except Exception as exc:
            self.last_trace_save_error = f"{type(exc).__name__}: {exc}"
            warning = "Trace Save Warning: trace could not be saved."
            if self.debug_mode:
                warning = f"{warning} {self.last_trace_save_error}"
            print(warning, file=sys.stderr)
        if self.debug_mode:
            self._print_block("Trace Summary", trace.format_summary())
        return final_answer

    def _save_task_history_after_task(
        self,
        task_state: TaskState,
        final_answer: str,
    ) -> None:
        """Save a Runtime-owned task record except for Memory-management-only turns."""

        if _is_memory_management_only_task(task_state):
            task_state.metadata["task_history_saved"] = False
            return
        task_summary = self._build_task_summary(task_state, final_answer)
        result = self.persistent_memory.add_task_summary(task_summary)
        task_state.metadata["task_history_saved"] = result.get("success") is True

    def _build_task_summary(self, task_state: TaskState, final_answer: str) -> dict[str, Any]:
        """Build a compact task history entry."""

        outcome_status = normalize_task_outcome(task_state.metadata.get("task_outcome_status"))
        result = "partial" if outcome_status == "partially_completed" else outcome_status
        summary = _compact_summary(final_answer or task_state.current_phase)
        return {
            "task_id": task_state.task_id,
            "task_type": task_state.task_type,
            "goal": task_state.user_goal,
            "result": result,
            "summary": summary,
            "modified_files": task_state.modified_files,
            "created_at": utc_now(),
            "source": "task_record",
        }

    def _execute_tool(
        self,
        task_state: TaskState,
        tool_name: str,
        raw_arguments: str,
    ) -> dict[str, Any]:
        """Compatibility wrapper; main execution uses ToolCallEnvelope."""

        parsed, parse_error = self._parse_tool_arguments_for_wrapper(raw_arguments)
        envelope = ToolCallEnvelope(
            call_id="",
            provider_call_id="",
            source=ToolCallSource.STRUCTURED,
            raw_name=tool_name,
            tool_name=base_tool_name(tool_name),
            canonical_name="",
            executable_name=tool_name,
            raw_arguments=raw_arguments or "{}",
            parsed_arguments=parsed,
            sanitized_arguments={},
            parse_error=parse_error,
            metadata={"runtime_generated_wrapper": True},
        )

        normalize_tool_call_envelope(envelope, mcp_registry=getattr(self, "mcp_registry", None))
        observation = self._execute_tool_envelope(task_state, envelope)
        return observation_to_legacy_dict(observation)

    def _execute_tool_envelope(
        self,
        task_state: TaskState,
        envelope: ToolCallEnvelope,
        exact_tool_call_loop_state: ExactToolCallLoopState | None = None,
        trace: AgentTrace | None = None,
        step: int = 0,
    ) -> ToolObservation:
        """Dispatch one structured ToolCallEnvelope through boundary and execution."""

        return dispatch_tool(self, task_state, envelope, exact_tool_call_loop_state, trace, step)

    @staticmethod
    def _parse_tool_arguments_for_wrapper(raw_arguments: str) -> tuple[dict[str, Any], str]:
        from core.tool_call_schema import parse_tool_arguments

        return parse_tool_arguments(raw_arguments)

    @staticmethod
    def _file_write_deny_only_preflight(
        task_state: TaskState,
        tool_name: str,
        arguments: dict[str, Any],
        raw_arguments: str,
    ) -> dict[str, Any] | None:
        """Compatibility wrapper; main execution uses ExecutionBoundary."""

        return _boundary_file_write_deny_only_preflight(task_state, tool_name, arguments, raw_arguments)

    @staticmethod
    def _file_tool_raw_path_guard(
        task_state: TaskState,
        tool_name: str,
        arguments: dict[str, Any],
        raw_arguments: str,
    ) -> dict[str, Any] | None:
        """Compatibility wrapper; main execution uses ExecutionBoundary."""

        return _boundary_file_tool_raw_path_guard(task_state, tool_name, arguments, raw_arguments)

    def _sanitize_write_file_arguments(self, task_state: TaskState, arguments: dict[str, Any]) -> None:
        """Compatibility wrapper for tests; main execution uses ExecutionBoundary."""

        _boundary_sanitize_write_file_arguments(task_state, arguments)

    def _update_task_state(
        self,
        task_state: TaskState,
        tool_name: str,
        arguments: Any,
        observation: dict[str, Any],
    ) -> None:
        """Update task state from one tool result."""

        task_state.current_cwd = str(build_path_context().project_root)
        base_tool = base_tool_name(tool_name)
        step_name = self._step_for_tool(base_tool, task_state.task_type)
        success = observation.get("success") is True
        record_completion_observation(task_state, tool_name, observation)
        data = observation.get("data") if isinstance(observation.get("data"), dict) else {}
        if base_tool in {"load_document", "load_documents_from_directory"}:
            task_state.record_document_load_result(base_tool, data, success=success)

        if success:
            task_state.consecutive_failures = 0
            successful_tools = task_state.metadata.setdefault("successful_tools", [])
            if isinstance(successful_tools, list) and base_tool not in successful_tools:
                successful_tools.append(base_tool)
            evidence = self._evidence_for_tool(base_tool, arguments, observation)
            task_state.mark_step_completed(step_name, evidence)
            self._record_side_effects(task_state, base_tool, arguments, observation)
            return

        task_state.consecutive_failures += 1
        if isinstance(arguments, dict):
            data = observation.setdefault("data", {})
            if isinstance(data, dict):
                for key in ("path", "file_path", "requested_path", "raw_path", "url", "sql", "command"):
                    if key not in data and arguments.get(key):
                        data[key] = str(arguments.get(key))
        task_state.record_tool_failure(tool_name, observation)
        if is_recoverable_observation(observation):
            data = observation.get("data") if isinstance(observation.get("data"), dict) else {}
            task_state.metadata["last_recoverable_tool_failure"] = {
                "tool": base_tool,
                "call_id": str(observation.get("call_id") or ""),
                "error_code": str(observation.get("error_code") or data.get("error_code") or ""),
                "recovery_reason": str(
                    observation.get("recovery_reason") or data.get("recovery_reason") or ""
                )[:240],
                "recoverable": True,
            }
            return
        task_state.mark_step_failed(step_name, str(observation.get("error", "tool failed")))
        if base_tool in {"load_document", "load_documents_from_directory"}:
            task_state.record_document_load_failure(tool_name, observation)
        if base_tool in {
            "search_document_chunks",
            "get_chunk",
            "list_chunks",
            "rebuild_chunks_for_document",
            "semantic_search_chunks",
            "hybrid_search_chunks",
            "rag_query",
            "embed_chunk",
            "embed_document_chunks",
            "embed_all_chunks",
        }:
            task_state.record_chunk_retrieval_failure(tool_name, observation)
        if base_tool in {"rag_query", "hybrid_search_chunks", "search_document_chunks"} and (
            task_state.task_profile and getattr(task_state.task_profile, "needs_rag", False)
        ):
            task_state.rag_used = True
            task_state.record_rag_retrieval_failure(tool_name, observation)
        if self._should_record_validation(task_state, base_tool):
            task_state.record_validation(tool_name, observation)

    @staticmethod
    def _attach_nearby_instruction_context(
        observation: ToolObservation,
        *,
        project_root: Path,
        system_paths: Any,
        loaded_paths: Any,
        claimed_paths: set[str],
    ) -> None:
        """Attach nearby rules only to a successful, real local-file Read observation."""

        if not observation.success:
            return
        metadata = observation.metadata if isinstance(observation.metadata, dict) else {}
        target = str(metadata.get("instruction_discovery_path") or "").strip()
        if not target or metadata.get("resource_type") != "file":
            return
        context = resolve_nearby_instruction_context(
            target,
            project_root=project_root,
            system_paths=system_paths,
            loaded_paths=loaded_paths,
            claimed_paths=claimed_paths,
        )
        claimed_paths.update((*context.paths, *context.unavailable_paths))
        sources = [
            {
                "path": source.path,
                "content": source.content,
                "applies_to": str(Path(target).expanduser().resolve()),
            }
            for source in context.sources
        ]
        loaded = [source["path"] for source in sources]
        observation.metadata["loaded_instruction_paths"] = loaded
        if context.unavailable_paths:
            observation.metadata["unavailable_instruction_paths"] = list(context.unavailable_paths)
        if sources:
            observation.data["nearby_instructions"] = sources

    def _record_side_effects(
        self,
        task_state: TaskState,
        tool_name: str,
        arguments: Any,
        observation: dict[str, Any],
    ) -> None:
        """Record execution facts, modified files, validation, and Git safety state."""

        record_side_effects(self, task_state, tool_name, arguments, observation)

    def _update_task_state_with_deferred_memory_notes(
        self,
        task_state: TaskState,
        tool_name: str,
        arguments: Any,
        observation: dict[str, Any],
        deferred: list[tuple[str, tuple[Any, ...], dict[str, Any]]],
    ) -> None:
        """Update state while keeping tool messages contiguous in Memory."""

        method_names = (
            "add_system_note",
            "add_document_note",
            "add_chunk_note",
            "add_vector_note",
            "add_rag_context_note",
            "add_fused_context_note",
        )
        originals = {name: getattr(self.memory, name) for name in method_names}

        def capture(method_name: str):
            def _captured(*args: Any, **kwargs: Any) -> None:
                deferred.append((method_name, args, kwargs))

            return _captured

        try:
            for name in method_names:
                setattr(self.memory, name, capture(name))
            self._update_task_state(task_state, tool_name, arguments, observation)
        finally:
            for name, method in originals.items():
                setattr(self.memory, name, method)

    def _flush_deferred_memory_notes(
        self, deferred: list[tuple[str, tuple[Any, ...], dict[str, Any]]]
    ) -> None:
        while deferred:
            method_name, args, kwargs = deferred.pop(0)
            getattr(self.memory, method_name)(*args, **kwargs)

    def _handle_guard_block(
        self,
        task_state: TaskState,
        guard: dict[str, str | bool],
    ) -> None:
        """Add guard guidance to memory without exposing it to users."""

        required_outcome = str(guard.get("suggested_action") or "")
        note = (
            "Validation Guard blocked final answer.\n"
            f"code: {guard.get('code')}\n"
            f"reason: {guard.get('reason')}\n"
            f"required_outcome: {required_outcome}"
        )
        if guard.get("code") == "document_required":
            note += "\nThis is a local document task. Do not use web tools to read local files."
        if guard.get("code") == "chunk_search_required":
            note += (
                "\nThis is a local document retrieval task. "
                "Use only successful document observations as evidence."
            )
        if guard.get("code") == "rag_retrieval_required":
            note += "\nThis is a RAG task. Use only successful retrieved evidence before answering."
        if guard.get("code") == "file_output_required":
            note += "\nThe user requested a file output."
        if guard.get("code") == "file_output_final_mismatch":
            note += (
                "\nThe draft final answer conflicts with the current task's file-output observation. "
                "Rewrite the final answer using only the current file output result; mention the current filename, path, or download_url."
            )
        self._print_block("Validation Guard", note)
        # Compatibility-only diagnostics. Normal Agent turns do not receive
        # validation-guard instructions in model-visible memory.

    def _handle_invalid_agent_prose_candidate(
        self,
        task_state: TaskState,
        *,
        validation: AgentProseValidation,
    ) -> bool:
        """Allow one repair for empty or raw-protocol Agent prose."""

        count = int(task_state.metadata.get("agent_prose_rejection_count") or 0) + 1
        task_state.metadata["agent_prose_rejection_count"] = count
        task_state.metadata["repair_attempt"] = count == 1
        if validation.raw_tool_text:
            task_state.metadata["raw_tool_rejection_count"] = (
                int(task_state.metadata.get("raw_tool_rejection_count") or 0) + 1
            )
            task_state.metadata["active_output_violation"] = True
            task_state.metadata["raw_tool_text_rejected"] = True
            task_state.metadata["raw_tool_text_rejected_names"] = list(
                validation.metadata.get("matched_tool_names") or []
            )
            names = ", ".join(validation.metadata.get("matched_tool_names") or [])
            note = (
                "Agent prose rejected: assistant emitted raw tool-call text in normal content. "
                "Tool calls are valid only through the structured tool_calls channel. "
                "Return ordinary user-facing prose without XML/function/JSON pseudo tool calls."
            )
            if names:
                note += f" Matched tool-like names: {names}."
            self.memory.add_system_note(note, note_type="tool_boundary")
            self._print_block("Tool Boundary", note)
        else:
            note = (
                "Agent prose rejected because it was empty. "
                "Return one non-empty user-facing response without a ToolCall."
            )
            self.memory.add_system_note(note, note_type="agent_prose_validation")
            self._print_block("Agent Prose Validation", note)
        return count > 1

    def _finalize_terminal_reason_with_responder(
        self,
        task_state: TaskState,
        trace: AgentTrace,
        step: int,
        *,
        reason: str,
        error_code: str,
        snapshot: FinalizationContextSnapshot | None = None,
        budget_decision: FinalizationContextBudgetDecision | None = None,
    ) -> str:
        """Naturalize an exceptional terminal reason before emergency finalization."""

        task_state.is_finished = True
        outcome = ToolOutcomeResolution(
            "terminal_failure",
            reason,
            status="failed",
            metadata={
                "error_code": error_code,
                "observation": {
                    "success": False,
                    "status": "failed",
                    "error": reason,
                    "error_code": error_code,
                    "data": {
                        "status": "failed",
                        "error": reason,
                        "error_code": error_code,
                    },
                },
            },
        )
        return self._build_final_answer_from_terminal_outcome(
            task_state,
            outcome,
            trace,
            step,
            trigger=error_code,
            snapshot=snapshot,
            budget_decision=budget_decision,
        )

    def _finalize_runtime_error_without_llm(
        self,
        task_state: TaskState,
        trace: AgentTrace,
        step: int,
        *,
        reason: str,
        error_code: str,
    ) -> str:
        """Finish an internal consistency failure without another model call."""

        task_state.is_finished = True
        outcome = ToolOutcomeResolution(
            "terminal_failure",
            reason,
            status="failed",
            failure_disposition="ordinary_failure",
            metadata={
                "error_code": error_code,
                "observation": {
                    "success": False,
                    "status": "failed",
                    "error": reason,
                    "error_code": error_code,
                    "data": {
                        "status": "failed",
                        "error": reason,
                        "error_code": error_code,
                    },
                },
            },
        )
        snapshot = self._build_finalization_snapshot(
            task_state=task_state,
            outcome=outcome,
            trace=trace,
            step=step,
            finalization_mode="runtime_consistency_failure",
            finalization_reason=reason,
        )
        snapshot, _ = self._budget_and_record_finalization_snapshot(
            snapshot=snapshot,
            trace=trace,
            step=step,
            llm_options=resolve_llm_call_options("final_answer", settings),
        )
        return emergency_answer(
            self,
            task_state,
            outcome,
            trace,
            step,
            snapshot=snapshot,
            reason=reason,
            fallback_reason=error_code,
            path_trigger=error_code,
            llm_skipped=True,
            skip_reason=error_code,
        )

    @staticmethod
    def _should_record_validation(task_state: TaskState, tool_name: str) -> bool:
        """Return True when a tool observation should count as validation."""

        if tool_name != "sandbox_exec":
            return False
        return bool(
            task_state.task_type == "coding"
            or task_state.current_phase == "validate_change"
            or structured_validation_required(task_state)
        )

    @staticmethod
    def _step_for_tool(tool_name: str, task_type: str) -> str:
        """Map a tool to a plan step."""

        if task_type == "research":
            mapping = {
                "web_search": "web_search",
                "fetch_url": "fetch_relevant_sources",
                "get_browser_status": "understand_question",
                "browser_extract_text": "fetch_relevant_sources",
                "browser_screenshot": "fetch_relevant_sources",
                "browser_list_links": "fetch_relevant_sources",
                "browser_click_and_extract": "fetch_relevant_sources",
                "browser_fill_form": "fetch_relevant_sources",
                "write_file": "write_output_file",
                "replace_in_file": "write_output_file",
                "load_document": "fetch_relevant_sources",
                "load_documents_from_directory": "fetch_relevant_sources",
                "list_documents": "understand_question",
                "find_documents": "understand_question",
                "search_document_chunks": "fetch_relevant_sources",
                "get_chunk": "fetch_relevant_sources",
                "list_chunks": "understand_question",
                "rebuild_chunks_for_document": "fetch_relevant_sources",
                "get_embedding_status": "understand_question",
                "embed_chunk": "fetch_relevant_sources",
                "embed_document_chunks": "fetch_relevant_sources",
                "embed_all_chunks": "fetch_relevant_sources",
                "semantic_search_chunks": "fetch_relevant_sources",
                "hybrid_search_chunks": "fetch_relevant_sources",
                "rag_query": "fetch_relevant_sources",
                "get_rag_status": "understand_question",
                "clear_rag_context": "understand_question",
                "list_vectors": "understand_question",
            }
            return mapping.get(tool_name, "understand_question")

        if task_type != "coding":
            return "execute_tools"

        mapping = {
            "get_project_tree": "inspect_project",
            "list_files": "inspect_project",
            "git_status": "check_git_status",
            "git_is_repo": "check_git_status",
            "git_log": "check_git_status",
            "web_search": "research_if_needed",
            "fetch_url": "research_if_needed",
            "get_browser_status": "research_if_needed",
            "browser_extract_text": "research_if_needed",
            "browser_screenshot": "research_if_needed",
            "browser_list_links": "research_if_needed",
            "browser_click_and_extract": "research_if_needed",
            "browser_fill_form": "research_if_needed",
            "find_files": "locate_files",
            "search_text": "locate_files",
            "read_file": "read_context",
            "replace_in_file": "apply_change",
            "write_file": "apply_change",
            "git_restore_file": "apply_change",
            "sandbox_exec": "validate_change",
            "git_diff": "review_diff",
            "git_diff_summary": "review_diff",
            "git_add": "review_diff",
            "git_commit": "final_summary",
        }
        return mapping.get(tool_name, "inspect_project")

    @staticmethod
    def _evidence_for_tool(
        tool_name: str,
        arguments: Any,
        observation: dict[str, Any],
    ) -> str:
        """Create short evidence text for a completed step."""

        arg_text = arguments if isinstance(arguments, dict) else {}
        if tool_name in {"replace_in_file", "write_file", "read_file"}:
            return f"{tool_name} succeeded for {arg_text.get('path', '')}"
        if tool_name in {
            "get_project_tree",
            "find_files",
            "search_text",
            "git_status",
            "git_is_repo",
            "git_diff",
            "git_diff_summary",
            "git_log",
            "git_add",
            "git_commit",
            "web_search",
            "fetch_url",
            "get_browser_status",
            "browser_extract_text",
            "browser_screenshot",
            "browser_list_links",
            "browser_click_and_extract",
            "browser_fill_form",
            "load_document",
            "load_documents_from_directory",
            "list_documents",
            "find_documents",
            "remove_document",
            "clear_documents",
            "list_chunks",
            "get_chunk",
            "search_document_chunks",
            "clear_chunks",
            "rebuild_chunks_for_document",
            "get_embedding_status",
            "embed_chunk",
            "embed_document_chunks",
            "embed_all_chunks",
            "semantic_search_chunks",
            "hybrid_search_chunks",
            "rag_query",
            "get_rag_status",
            "clear_rag_context",
            "list_vectors",
            "clear_vectors",
        }:
            return f"{tool_name} succeeded"
        return f"{tool_name} succeeded"

    @staticmethod
    def _sandbox_guard(tool_name: str, arguments: dict[str, Any]) -> dict[str, Any] | None:
        """Compatibility wrapper; main execution uses ExecutionBoundary."""

        return _boundary_sandbox_guard(tool_name, arguments)

    def _browser_guard(self, tool_name: str, arguments: dict[str, Any]) -> dict[str, Any] | None:
        """Compatibility wrapper; main execution uses ExecutionBoundary."""

        return _boundary_browser_guard(self.browser_policy, tool_name, arguments)

    def _add_mcp_runtime_note(self) -> None:
        """Add a safe MCP runtime summary when MCP is enabled."""

        status = getattr(self, "mcp_runtime_status", None)
        if not status or not status.enabled:
            return
        if not status.tool_names:
            note = "MCP enabled but no tools discovered."
            if status.errors:
                codes = [str(item.get("code", "")) for item in status.errors[:5] if isinstance(item, dict)]
                note += f" Diagnostics: {', '.join(code for code in codes if code)}."
        else:
            names = "\n".join(f"- {name}" for name in status.tool_names[:20])
            note = f"MCP runtime tools available:\n{names}"
        self.memory.add_system_note(note.strip(), note_type="mcp_runtime")

    def _apply_retired_execution_tool_request_guard(self, task_state: TaskState) -> None:
        """Prevent exact retired execution tool requests from becoming sandbox_exec plans."""

        callable_tool_names = set(self.tools)
        retired = _requested_retired_execution_tools(task_state.task_profile, callable_tool_names)
        if not retired:
            return
        metadata = task_state.metadata if isinstance(task_state.metadata, dict) else {}
        task_state.metadata = metadata
        metadata["retired_execution_tool_request_blocked"] = True
        metadata["retired_execution_tool_names"] = list(retired)
        metadata["retired_execution_tool_reason"] = "requested_tool_not_in_current_tools_schema"

        plan = _task_state_tool_plan(task_state)
        if plan:
            original_primary = str(plan.get("primary_tool") or "")
            original_capability = str(plan.get("primary_capability") or "")
            plan["retired_execution_tool_request_blocked"] = True
            plan["retired_execution_tool_names"] = list(retired)
            plan["unavailable_tools"] = _stable_unique_strings(
                [*(plan.get("unavailable_tools") or []), *retired]
            )
            plan["blocked_tools"] = _stable_unique_strings([*(plan.get("blocked_tools") or []), *retired])
            plan["safety_warnings"] = _stable_unique_strings(
                [
                    *(plan.get("safety_warnings") or []),
                    *(f"retired_tool_unavailable:{name}" for name in retired),
                ]
            )
            if original_primary == "sandbox_exec" and original_capability in {
                "validation",
                "python_sandbox",
                "shell_sandbox",
            }:
                plan["primary_tool"] = ""
                plan["primary_capability"] = ""
                plan["tool_priority"] = []
                plan["supporting_tool_priority"] = [
                    tool
                    for tool in _stable_unique_strings(plan.get("supporting_tool_priority") or [])
                    if tool != "sandbox_exec"
                ]
                plan["fallback_tool_priority"] = [
                    tool
                    for tool in _stable_unique_strings(plan.get("fallback_tool_priority") or [])
                    if tool != "sandbox_exec"
                ]
                plan["fallback_reason"] = "retired_execution_tool_unavailable"
                metadata["retired_execution_tool_suppressed_primary_tool"] = original_primary
                metadata["retired_execution_tool_suppressed_primary_capability"] = original_capability
            routing = metadata.get("capability_routing")
            if isinstance(routing, dict):
                routing["tool_plan"] = plan
                routing["retired_execution_tool_request_blocked"] = True
                routing["retired_execution_tool_names"] = list(retired)
                routing["tool_selection_primary_tool"] = plan.get("primary_tool", "")
                routing["tool_selection_primary_capability"] = plan.get("primary_capability", "")
                routing["primary_tool"] = plan.get("primary_tool", "")
                routing["primary_capability"] = plan.get("primary_capability", "")
                routing["fallback_reason"] = plan.get("fallback_reason", routing.get("fallback_reason", ""))
            metadata["tool_plan"] = plan
        self.memory.add_system_note(
            "The user explicitly named a retired execution tool that is not present in the current tools array: "
            + ", ".join(retired)
            + ". Do not substitute sandbox_exec for that exact tool request. Answer that the requested tool is unavailable; mention sandbox_exec only as the current general command tool if useful.",
            note_type="tool_availability",
        )

    def _add_rag_context_from_evidence(self, evidence_chunks: list[dict[str, Any]]) -> None:
        """Inject only sufficient evidence chunks into memory."""

        if evidence_chunks:
            self.memory.add_rag_context_note(self.rag_engine.build_context(evidence_chunks))
        else:
            self.memory.add_rag_context_note("No sufficient evidence was found in loaded documents.")

    def _add_fused_context(self, task_state: TaskState, rag_result: dict[str, Any] | None = None) -> None:
        """Inject fused RAG plus memory context."""

        result = self.context_fusion.build_fused_context(
            user_input=task_state.user_goal,
            task_state=task_state,
            persistent_memory=self.persistent_memory,
            rag_result=rag_result,
        )
        data = result.get("data", {}) if result.get("success") else {}
        if isinstance(data, dict) and data.get("context_text"):
            self.memory.add_fused_context_note(str(data["context_text"]))

    def _print_step_header(self, step: int) -> None:
        """Print a clear step separator when debug mode is enabled."""

        if self.debug_mode:
            print(f"\n========== Agent Step {step} ==========")

    def _print_block(self, title: str, content: str) -> None:
        """Print one labeled log block when debug mode is enabled."""

        if self.debug_mode:
            print(f"\n{title}:")
            print(content)

    def _print_json_block(self, title: str, payload: dict[str, Any]) -> None:
        """Print one labeled JSON log block when debug mode is enabled."""

        if self.debug_mode:
            print(f"\n{title}:")
            print(json.dumps(payload, ensure_ascii=False, indent=2))
