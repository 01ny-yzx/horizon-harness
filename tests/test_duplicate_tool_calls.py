"""A bad model response must not execute even the valid prefix of its batch."""

import json
import threading
import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

from core.agent.prompts import PromptBuilder
from core.agent_access_policy import access_mode_scope
from core.initial_agent_turn import (
    parse_initial_agent_turn,
    task_state_from_initial_direct_answer,
)
from core.loop import AgentLoop
from core.memory import Memory
from core.message_validator import validate_openai_tool_messages
from core.runtime_metrics import RuntimeMetrics
from core.trace import AgentTrace
from core.workspace import WorkspaceManager
from providers.mock import MockProvider, assistant_message
from providers.openai_compatible import LLMProviderError, is_context_overflow_failure


def batch(*calls):
    return assistant_message("", [
        SimpleNamespace(
            id=call_id,
            function=SimpleNamespace(name="sandbox_exec", arguments=json.dumps({"command": command})),
        )
        for call_id, command in calls
    ])


def rejected_batch():
    return batch(("prefix", "printf rejected"), ("collision", "printf a"), ("collision", "printf b"))


class DuplicateToolCalls(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        manager = WorkspaceManager(root / "workspaces", database_path=root / "horizon.db")
        self.enterContext(patch("core.loop.WorkspaceManager", return_value=manager))
        self.enterContext(access_mode_scope("full_access"))
        self.commands = []

    def agent(self, responses, *, max_steps=3):
        provider = MockProvider(responses=responses)
        agent = AgentLoop(provider, Memory(), max_steps=max_steps)

        def execute(command, **kwargs):
            self.commands.append((len(provider.calls), command))
            return {"success": True, "data": {"exit_code": 0, "command": command}}

        agent.tools["sandbox_exec"] = execute
        return agent

    def test_dictionary_response_rejects_duplicate_ids_even_across_tools(self):
        calls = [
            {"id": call_id, "function": {"name": name, "arguments": "{}"}}
            for call_id, name in (("a", "read_file"), (" a ", "list_files"))
        ]
        result = parse_initial_agent_turn(
            {"tool_calls": calls}, surface_tool_names=["read_file", "list_files"]
        )
        self.assertEqual(result.failure_category, "model_output")
        self.assertTrue(result.retryable)
        self.assertEqual(result.error_code, "duplicate_tool_call_id")
        self.assertFalse(result.tool_calls)

    def test_ids_are_compared_as_the_session_would_store_them(self):
        reply = batch(("id-?", "printf a"), ("id-\ud800", "printf b"))
        result = parse_initial_agent_turn(reply, surface_tool_names=["sandbox_exec"])
        self.assertEqual(result.error_code, "duplicate_tool_call_id")

    def test_initial_retry_dispatches_only_corrected_batch(self):
        corrected = batch(("left", "printf a"), ("right", "printf b"))
        agent = self.agent([rejected_batch(), corrected, "done"], max_steps=2)
        self.assertEqual(agent.run("run both"), "done")
        self.assertEqual(self.commands, [(2, "printf a"), (2, "printf b")])
        self.assert_repair(agent, 0)

    def test_continuation_retry_does_not_consume_a_step_or_repeat_a_previous_action(self):
        earlier = batch(("done", "printf first"))
        corrected = batch(("next", "printf second"))
        agent = self.agent([earlier, rejected_batch(), corrected, "done"])
        self.assertEqual(agent.run("run both"), "done")
        self.assertEqual(self.commands, [(1, "printf first"), (3, "printf second")])
        self.assert_repair(agent, 1)

    def assert_repair(self, agent, index):
        self.assertEqual(len(agent.llm.calls), index + 3)
        original, repair = agent.llm.calls[index:index + 2]
        self.assertEqual(original["tools"], repair["tools"])
        self.assertEqual(original["options"], repair["options"])
        self.assertEqual(original["messages"], repair["messages"][:-1])
        self.assertIn("unique", repair["messages"][-1]["content"].lower())
        for request in agent.llm.calls:
            validate_openai_tool_messages(request["messages"])
            self.assertNotIn("printf rejected", repr(request["messages"]))
        self.assertNotIn("printf rejected", repr(agent.memory.messages))

    def test_exhausted_repair_does_not_dispatch_or_claim_success(self):
        for first in ([], [batch(("done", "printf first"))]):
            with self.subTest(continuation=bool(first)):
                self.commands.clear()
                same = batch(("same", "printf x"), ("same", "printf x"))
                agent = self.agent([*first, same, same, "unexpected third attempt"])
                answer = agent.run("run commands")
                self.assertEqual(self.commands, [(1, "printf first")] if first else [])
                self.assertEqual(len(agent.llm.calls), len(first) + 2)
                self.assertEqual(agent._session_work_item_outcome, "failed")
                self.assertIn("重复", answer)
                self.assertNotIn("printf x", answer)
                self.assertNotIn("printf x", repr(agent.memory.messages))
                stages = agent._runtime_metrics.llm_calls_by_stage
                attempts = stages["agent_continuation" if first else "initial_agent_turn"]
                self.assertEqual([a["error_code"] for a in attempts], ["duplicate_tool_call_id"] * 2)

    def test_cancellation_before_repair_prevents_another_provider_request(self):
        for first in ([], [batch(("done", "printf first"))]):
            with self.subTest(continuation=bool(first)):
                self.commands.clear()
                agent = self.agent([*first, rejected_batch(), "too late"])
                agent._session_cancelled = threading.Event()
                chat = agent.llm.chat

                def interrupted_chat(*args, **kwargs):
                    message = chat(*args, **kwargs)
                    if len(agent.llm.calls) == len(first) + 1:
                        agent._session_cancelled.set()
                    return message

                with patch.object(agent.llm, "chat", interrupted_chat), self.assertRaises(InterruptedError):
                    agent.run("run commands")
                self.assertEqual(len(agent.llm.calls), len(first) + 1)
                self.assertEqual(self.commands, [(1, "printf first")] if first else [])

    def test_cancellation_during_repair_discards_the_reply(self):
        for first in ([], [batch(("done", "printf first"))]):
            with self.subTest(continuation=bool(first)):
                self.commands.clear()
                agent = self.agent([*first, rejected_batch(), "late answer"])
                agent._session_cancelled = threading.Event()
                chat = agent.llm.chat

                def cancel_on_repair(*args, **kwargs):
                    message = chat(*args, **kwargs)
                    if len(agent.llm.calls) == len(first) + 2:
                        agent._session_cancelled.set()
                    return message

                with patch.object(agent.llm, "chat", cancel_on_repair), self.assertRaises(InterruptedError):
                    agent.run("run commands")
                self.assertNotIn("late answer", repr(agent.memory.messages))

    def test_rejected_metadata_cannot_trigger_context_recovery(self):
        invalid = rejected_batch()
        invalid.reasoning_content = "prompt is too long"
        agent = self.agent([invalid, invalid, "too late"])
        with patch.object(PromptBuilder, "recover_overflow", return_value=None) as recover:
            agent.run("run commands")
        recover.assert_not_called()

    def test_transient_provider_error_before_first_response_does_not_consume_id_repair(self):
        agent = self.agent(["timeout", rejected_batch(), batch(("ok", "printf a")), "done"])
        chat = agent.llm.chat

        def timeout_once(*args, **kwargs):
            message = chat(*args, **kwargs)
            if len(agent.llm.calls) == 1:
                raise LLMProviderError("timeout", code="timeout", retryable=True, response_headers={"retry-after": "0"})
            return message

        with patch.object(agent.llm, "chat", timeout_once):
            self.assertEqual(agent.run("run command"), "done")
        self.assert_repair(agent, 1)
        self.assertEqual(self.commands, [(3, "printf a")])

    def test_replay_between_valid_turns_still_executes_only_once(self):
        action = batch(("same", "printf once"))
        agent = self.agent([action, action, "done"])
        self.assertEqual(agent.run("run once"), "done")
        self.assertEqual(self.commands, [(1, "printf once")])
        self.assertEqual(len(agent.llm.calls), 3)

    def test_tool_free_chat_cannot_project_a_tool_batch(self):
        agent = self.agent([rejected_batch()])
        state = task_state_from_initial_direct_answer("chat")
        trace = AgentTrace(state.task_id, state.user_goal, state.task_type)
        with patch.object(agent, "_record_session_assistant_output") as record:
            agent._run_simple_fast_path("chat", state, trace, RuntimeMetrics(), project_root=Path.cwd())
        record.assert_not_called()
        self.assertEqual(len(agent.llm.calls), 1)
        self.assertEqual(agent.llm.calls[0]["tools"], [])
        self.assertEqual(state.outcome_status, "failed")
        self.assertNotIn("printf rejected", repr(agent.memory.messages))

    def test_correction_with_missing_ids_is_also_rejected_as_a_whole(self):
        for missing in ("", "  ", None):
            with self.subTest(missing=missing):
                self.commands.clear()
                incomplete = batch(("prefix", "printf rejected"), (missing, "printf a"), (missing, "printf b"))
                agent = self.agent([batch(("done", "printf first")), rejected_batch(), incomplete, "too late"])
                answer = agent.run("run commands")
                self.assertEqual(self.commands, [(1, "printf first")])
                self.assertEqual(len(agent.llm.calls), 3)
                self.assertEqual(agent._session_work_item_outcome, "failed")
                self.assertIn("ID", answer)

    def test_context_rebuild_preserves_the_correction_and_its_retry_limit(self):
        def rebuild(request, error):
            if is_context_overflow_failure(error):
                return replace(request, messages=[{"role": "user", "content": "compressed"}])

        for first in ([], [batch(("done", "printf first"))]):
            with self.subTest(continuation=bool(first)):
                self.commands.clear()
                agent = self.agent([*first, rejected_batch(), "overflow", rejected_batch(), "too late"])
                chat = agent.llm.chat

                def overflow_once(*args, **kwargs):
                    message = chat(*args, **kwargs)
                    if len(agent.llm.calls) == len(first) + 2:
                        raise LLMProviderError("context too long", code="context_overflow")
                    return message

                with (
                    patch.object(agent.llm, "chat", overflow_once),
                    patch.object(PromptBuilder, "recover_overflow", side_effect=rebuild),
                ):
                    answer = agent.run("run commands")
                self.assertEqual(len(agent.llm.calls), len(first) + 3)
                correction = agent.llm.calls[-2]["messages"][-1]
                self.assertEqual(agent.llm.calls[-1]["messages"], [
                    {"role": "user", "content": "compressed"}, correction,
                ])
                self.assertEqual(self.commands, [(1, "printf first")] if first else [])
                self.assertIn("重复", answer)
