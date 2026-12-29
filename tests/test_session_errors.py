"""Offline execution contracts shared by live events and durable history."""

import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from config.settings import Settings
from core.model_connections import ModelConnections, ModelUnconfiguredError
from core.session import SessionService
from core.session_execution import SessionExecution
from core.session_live import session_live
from core.session_run_status import run_outcome
from core.session_runner import SessionRunner, SessionWorkItemFailed
from core.system_context import SystemContextInitializationBlocked
from providers.streaming import stream_context


class ModelConfigurationErrors(unittest.TestCase):
    def test_newly_saved_key_cannot_authorize_a_snapshot_without_credentials(self):
        directory = self.enterContext(TemporaryDirectory())
        connections = ModelConnections(Path(directory), Settings(llm_api_key=""))
        key = connections.default_id
        # Simulate a concurrent save between reading and validating the connection.
        with patch.object(connections, "_saved", side_effect=[{}, {key: {"api_key": "later"}}]):
            with self.assertRaises(ModelUnconfiguredError):
                connections.runtime_settings(key, "example")

    def test_system_context_error_does_not_publish_source_names(self):
        failure = SystemContextInitializationBlocked(["private-project-path"])
        self.assertEqual(run_outcome(cancelled=False, model_failed=False, failure=failure), {
            "status": "failed",
            "error": {
                "code": "system_context_unavailable",
                "message": "无法加载本地记忆或项目指令，请检查本地数据与文件权限",
            },
        })


class SessionErrors(unittest.TestCase):
    def setUp(self):
        directory = self.enterContext(TemporaryDirectory())
        self.enterContext(patch.dict(os.environ, HORIZON_USER_DATA_ROOT=directory))
        self.root = Path(directory)
        self.service = SessionService(self.root / "test.db")
        self.session_id = self.service.create(
            user_id="u", project_id="p", workspace_id="u/p", directory=directory,
        ).id
        self.addCleanup(session_live.discard, self.session_id)
        self.cursor = session_live.read(self.session_id).cursor

    def resume(self, work):
        database = self.service.database
        execution = SessionExecution(
            database=database, runner_resolver=lambda _: SessionRunner(work, database=database),
        )
        execution.resume(self.session_id)

    def assert_finished(self, outcome, *signals):
        live = session_live.read(self.session_id, after=self.cursor).events
        self.assertEqual(
            [event.type for event in live],
            ["run.started", *signals, "session.run.finished", "run.ended"],
        )
        self.assertEqual(live[-1].data, outcome)
        history = self.service.events.read_aggregate(self.session_id)
        self.assertEqual(history[-1].type, "session.run.finished")
        self.assertEqual(history[-1].data, {"session_id": self.session_id, **outcome})

    def test_unrelated_value_error_with_identical_text_is_an_execution_failure(self):
        def work(*_):
            raise ValueError("请先配置这个服务的 API Key")

        with self.assertLogs("core.session_execution", "ERROR"), self.assertRaises(ValueError):
            self.resume(work)
        self.assert_finished({"status": "failed", "error": {
            "code": "execution_failed", "message": "运行器执行出错，请检查本地配置与日志",
        }})

    def test_missing_key_survives_changed_exception_text_without_leaking_details(self):
        connections = ModelConnections(self.root, Settings(llm_api_key=""))
        with self.assertRaisesRegex(ValueError, "请先配置这个服务的 API Key") as caught:
            connections.validate_choice(connections.default_id, "example")
        caught.exception.args = ("private-provider-detail",)

        def work(*_):
            raise caught.exception

        with self.assertLogs("core.session_execution", "ERROR") as logs, self.assertRaises(ValueError) as raised:
            self.resume(work)
        self.assertIs(raised.exception, caught.exception)
        self.assert_finished({"status": "failed", "error": {
            "code": "model_unconfigured", "message": "请先配置这个服务的 API Key",
        }})
        self.assertNotIn("private-provider-detail", repr(logs.output))

    def test_provider_signal_overrides_returned_failure_and_leaves_queue_unclaimed(self):
        queued = [
            self.service.prompt(self.session_id, text, delivery="queue", resume=False)
            for text in ("first", "later")
        ]
        self.cursor = session_live.read(self.session_id).cursor

        def work(*_):
            stream_context("final_answer").emit("llm.failed", {"call_id": "one"})
            return "failed"

        with self.assertLogs("core.session_execution", "ERROR"), self.assertRaises(SessionWorkItemFailed):
            self.resume(work)
        self.assert_finished({"status": "failed", "error": {
            "code": "provider_failed", "message": "模型调用失败，请检查模型配置、连接和服务状态",
        }}, "llm.failed")
        pending = self.service.inputs.pending(self.session_id, "queue", unclaimed=True)
        self.assertEqual([item.id for item in pending], [item.id for item in queued])

    def test_interruption_overrides_both_provider_failure_and_exception(self):
        def work(text, promotion, cancelled):
            stream_context("final_answer").emit("llm.failed", {"call_id": "one"})
            cancelled.set()
            raise InterruptedError("private cancellation details")

        with self.assertNoLogs("core.session_execution", "ERROR"), self.assertRaises(InterruptedError):
            self.resume(work)
        self.assert_finished({"status": "interrupted"}, "llm.failed")

    def test_successful_retry_clears_provider_failure_without_durable_outcome(self):
        def work(*_):
            context = stream_context("final_answer")
            context.emit("llm.failed", {"call_id": "one"})
            context.emit("llm.ended", {"call_id": "two"})

        self.resume(work)
        live = session_live.read(self.session_id, after=self.cursor).events
        self.assertEqual([event.type for event in live], ["run.started", "llm.failed", "llm.ended", "run.ended"])
        self.assertEqual(live[-1].data, {"status": "completed"})
        self.assertEqual(self.service.transcript(self.session_id), [])
