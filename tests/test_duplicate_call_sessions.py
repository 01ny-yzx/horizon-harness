"""Exercise whole-response rejection through the durable Session entry point."""

import json
import os
import unittest
from functools import partial
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

from core.agent_factory import build_session_runner, create_session_for_workspace
from core.loop import AgentLoop
from core.mcp_registry import MCPRegistry
from core.mcp_runtime import MCPRuntimeStatus
from core.message_validator import validate_openai_tool_messages
from core.session import SessionService
from core.session_execution import SessionExecution
from core.session_live import session_live
from core.session_message_updater import (
    STEP_ENDED,
    STEP_FAILED,
    STEP_STARTED,
    SYNTHETIC,
    TOOL_INPUT_STARTED,
)
from core.session_run_status import RUN_FINISHED
from core.session_runner import SessionWorkItemFailed
from core.session_runtime_projection import project_session_history
from core.working_directory import working_directory_context
from providers.mock import MockProvider, assistant_message


def batch(*ids, text="", tool="get_workspace_status", arguments="{}"):
    return assistant_message(text, [
        SimpleNamespace(id=call_id, function=SimpleNamespace(name=tool, arguments=arguments))
        for call_id in ids
    ])


def malformed():
    # The valid prefix must be rejected along with both occurrences of the duplicate.
    return batch("discard_prefix", "discard_twice", "discard_twice", text="discard_prose")


class DuplicateCallSessions(unittest.TestCase):
    def setUp(self):
        directory = self.enterContext(TemporaryDirectory())
        self.enterContext(patch.dict(os.environ, HORIZON_USER_DATA_ROOT=directory))
        self.enterContext(working_directory_context(directory))
        workspace, session = create_session_for_workspace("u", "p")
        self.session_id = session.id
        self.addCleanup(session_live.discard, session.id)
        self.executions = []

        def record_execution(**kwargs):
            self.executions.append(len(self.provider.calls))
            return {"success": True, "data": {"request": self.executions[-1]}}

        self.enterContext(patch.dict(
            "tools.registry.ALL_TOOLS", get_workspace_status=record_execution, sandbox_exec=record_execution,
        ))
        runtime = SimpleNamespace(
            snapshot=lambda: (MCPRegistry(), MCPRuntimeStatus(enabled=False, config_path=""))
        )
        execution = SessionExecution(
            workspace.database_path,
            runner_resolver=lambda stored: build_session_runner(
                stored, llm_factory=lambda: self.provider, runtime_manager_factory=lambda: runtime,
            ),
        )
        self.service = SessionService(workspace.database_path, execution=execution)

    def queue(self, text):
        return self.service.prompt(self.session_id, text, delivery="queue", resume=False)

    def assert_correction(self, index):
        first, retry = self.provider.calls[index:index + 2]
        self.assertTrue(first["tools"])
        self.assertEqual(retry["tools"], first["tools"])
        self.assertNotEqual(retry["messages"], first["messages"])
        for request in self.provider.calls:
            validate_openai_tool_messages(request["messages"])
            for message in request["messages"]:
                if message["role"] == "assistant":
                    self.assertNotIn("discard_", repr(message))
        self.assertEqual(
            [m["tool_call_id"] for m in retry["messages"] if m["role"] == "tool"],
            ["earlier"] if index else [],
        )

    def assert_history(self, ids):
        events = self.service.events.read_aggregate(self.session_id)
        self.assertNotIn("discard_", repr(events))
        self.assertEqual([e.data["call_id"] for e in events if e.type == TOOL_INPUT_STARTED], ids)
        self.assertCountEqual(
            [e.data["assistant_message_id"] for e in events if e.type == STEP_STARTED],
            [e.data["assistant_message_id"] for e in events if e.type in (STEP_ENDED, STEP_FAILED)],
        )
        messages = self.service.context(self.session_id)
        self.assertNotIn("discard_", repr(messages))
        history = project_session_history(messages)
        validate_openai_tool_messages(history)
        self.assertEqual([m["tool_call_id"] for m in history if m["role"] == "tool"], ids)
        return history

    def test_same_id_in_separate_turns_replays_the_completed_effect(self):
        def command():
            return batch("same", tool="sandbox_exec", arguments='{"command":"echo test"}')

        self.provider = MockProvider(responses=[command(), command(), "done"])
        with patch.dict(os.environ, AGENT_ACCESS_MODE="full_access"):
            self.queue("Run the command")
            self.service.resume(self.session_id)
        self.assertEqual(len(self.provider.calls), 3)
        self.assertEqual(self.executions, [1])
        history = self.assert_history(["same", "same"])
        results = [json.loads(m["content"]) for m in history if m["role"] == "tool"]
        self.assertEqual([r["data"]["idempotent_replay"] for r in results], [False, True])

    def test_tools_disabled_final_response_uses_fallback_without_projecting_calls(self):
        self.provider = MockProvider(responses=[batch("earlier"), malformed()])
        self.queue("Check workspace status")
        with patch("core.agent_factory.AgentLoop", partial(AgentLoop, max_steps=1)):
            self.service.resume(self.session_id)
        self.assertEqual(len(self.provider.calls), 2)
        self.assertTrue(self.provider.calls[0]["tools"])
        self.assertEqual(self.provider.calls[1]["tools"], [])
        self.assertEqual(self.executions, [1])
        history = self.assert_history(["earlier"])
        fallback = self.service.events.read_aggregate(self.session_id)[-1]
        self.assertEqual(fallback.type, SYNTHETIC)
        self.assertTrue(fallback.data["text"].strip())
        self.assertEqual(history[-1], {"role": "assistant", "content": fallback.data["text"]})

    def check_recovery(self, earlier, invalid=None):
        prefix = [batch("earlier")] if earlier else []
        self.provider = MockProvider(responses=[*prefix, invalid or malformed(), batch("corrected"), "done"])
        self.queue("Check workspace status")
        self.service.resume(self.session_id)
        self.assertEqual(len(self.provider.calls), len(prefix) + 3)
        self.assertEqual(self.executions, [1, 3] if earlier else [2])
        self.assert_correction(len(prefix))
        history = self.assert_history(["earlier", "corrected"] if earlier else ["corrected"])
        self.assertEqual(history[-1], {"role": "assistant", "content": "done"})

    def test_initial_batch_is_replaced_before_persistence(self):
        self.check_recovery(earlier=False)

    def test_single_blank_id_in_initial_batch_is_corrected_before_persistence(self):
        self.check_recovery(earlier=False, invalid=batch("discard_prefix", "  "))

    def test_continuation_is_replaced_without_replaying_prior_work(self):
        self.check_recovery(earlier=True)

    def check_failure(self, earlier, correction=None):
        prefix = [batch("earlier")] if earlier else []
        self.provider = MockProvider(responses=[*prefix, malformed(), correction or malformed(), "resumed"])
        self.queue("Check workspace status")
        later = self.queue("Next request")
        with self.assertLogs("core.session_execution", "ERROR"), self.assertRaises(SessionWorkItemFailed):
            self.service.resume(self.session_id)
        self.assertEqual(len(self.provider.calls), len(prefix) + 2)
        self.assertEqual(self.executions, [1] if earlier else [])
        self.assert_correction(len(prefix))
        self.assert_history(["earlier"] if earlier else [])
        event = self.service.events.read_aggregate(self.session_id)[-1]
        self.assertEqual((event.type, event.data["status"]), (RUN_FINISHED, "failed"))
        pending = self.service.inputs.pending(self.session_id, "queue", unclaimed=True)
        self.assertEqual([item.id for item in pending], [later.id])

        self.service.resume(self.session_id)
        self.assertEqual(len(self.provider.calls), len(prefix) + 3)
        self.assertEqual(self.executions, [1] if earlier else [])
        self.assertEqual(self.service.inputs.pending(self.session_id, "queue"), [])
        validate_openai_tool_messages(self.provider.calls[-1]["messages"])
        history = self.assert_history(["earlier"] if earlier else [])
        self.assertEqual(
            [m["content"] for m in history if m["role"] == "user"],
            ["Check workspace status", "Next request"],
        )
        self.assertEqual(history[-1], {"role": "assistant", "content": "resumed"})

    def test_repeated_initial_violation_stops_the_queue_until_resume(self):
        self.check_failure(earlier=False)

    def test_repeated_continuation_violation_stops_the_queue_until_resume(self):
        self.check_failure(earlier=True)

    def test_blank_and_missing_ids_in_continuation_correction_reject_the_whole_batch(self):
        correction = batch("discard_prefix", "  ", None, text="discard_prose")
        del correction.tool_calls[-1].id
        self.check_failure(earlier=True, correction=correction)
