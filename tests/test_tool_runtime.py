"""Effects that must happen at most once, even when execution fails."""

import threading
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

from core.agent_access_policy import access_mode_scope
from core.loop import AgentLoop
from core.memory import Memory
from core.state import TaskState
from core.tool_call_grants import register_tool_call_grant
from core.tool_call_schema import build_structured_tool_call_envelope
from core.trace import AgentTrace
from core.workspace import WorkspaceManager
from providers.mock import MockProvider


def status_call():
    return build_structured_tool_call_envelope(
        SimpleNamespace(
            id="status-1",
            function=SimpleNamespace(name="get_workspace_status", arguments="{}"),
        )
    )


class ToolRuntimeTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        root = Path(directory.name)
        manager = WorkspaceManager(root / "workspaces", database_path=root / "horizon.db")
        with patch("core.loop.WorkspaceManager", return_value=manager):
            self.agent = AgentLoop(MockProvider(), Memory())
        self.state = TaskState.create("inspect", "simple", [])

    def test_final_trace_and_session_follow_task_outcome_even_if_memory_delete_differs(self):
        for outcome, deleted in (("failed", True), ("completed", False), ("partially_completed", True)):
            with self.subTest(outcome=outcome):
                state = TaskState.create("inspect", "simple", [])
                state.outcome_status = outcome
                state.metadata["memory_delete_result"] = {"success": deleted}
                trace = AgentTrace(state.task_id, state.user_goal, state.task_type)
                self.agent._finish_with_trace(trace, state, "response")
                self.assertEqual(self.agent._session_work_item_outcome, outcome)
                finals = [event.success for event in trace.events if event.event_type == "final"]
                self.assertEqual(finals, [outcome == "completed"])

    def test_one_chunk_observation_refreshes_the_document_index_once(self):
        updates = []

        def format_index():
            updates.append("documents")
            return "document list"

        self.agent.document_store.format_for_prompt = format_index
        self.agent._record_side_effects(self.state, "list_chunks", {}, {"success": True, "data": {}})
        self.assertEqual(updates, ["documents"])
        self.assertEqual(self.agent.memory.messages[-1]["content"], "document list")

    def test_failure_after_dispatch_is_replayed_without_running_the_tool_again(self):
        for error in (TypeError("bad argument"), RuntimeError("provider failed")):
            with self.subTest(error=type(error)), access_mode_scope("full_access"):
                calls = []
                state = TaskState.create("inspect", "simple", [])
                call = build_structured_tool_call_envelope(
                    SimpleNamespace(
                        id="exec-1",
                        function=SimpleNamespace(name="sandbox_exec", arguments='{"command":"echo test"}'),
                    )
                )
                grant = register_tool_call_grant(
                    state,
                    call_id=call.call_id,
                    provider_call_id=call.provider_call_id,
                    canonical_name=call.canonical_name,
                    executable_name=call.executable_name,
                    arguments=call.parsed_arguments,
                    source=call.source,
                    raw_arguments=call.raw_arguments,
                )
                self.assertTrue(grant.allowed)
                call.metadata.update(
                    execution_grant_required=True, grant_registered_arguments=call.parsed_arguments
                )

                def fail(**kwargs):
                    calls.append("dispatched")
                    raise error

                self.agent.tools["sandbox_exec"] = fail
                first = self.agent._execute_tool_envelope(state, call)
                replay = self.agent._execute_tool_envelope(state, call)
                self.assertFalse(first.success)
                self.assertTrue(first.data["real_execution"])
                self.assertEqual(replay.error_code, first.error_code)
                self.assertTrue(replay.data["idempotent_replay"])
                self.assertFalse(replay.data["real_execution"])
                self.assertEqual(calls, ["dispatched"])

    def test_cancellation_before_dispatch_does_not_consume_the_call_id(self):
        calls = []

        def read():
            calls.append("dispatched")
            return {"success": True, "data": {"status": "ready"}}

        self.agent.tools["get_workspace_status"] = read
        self.agent._session_cancelled = threading.Event()
        self.agent._session_cancelled.set()
        with access_mode_scope("read_only"):
            cancelled = self.agent._execute_tool_envelope(self.state, status_call())
            self.assertFalse(cancelled.data["real_execution"])
            self.assertEqual(calls, [])
            self.agent._session_cancelled.clear()
            self.assertTrue(self.agent._execute_tool_envelope(self.state, status_call()).success)
        self.assertEqual(calls, ["dispatched"])
