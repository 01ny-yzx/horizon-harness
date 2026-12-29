"""State shared across provider turns, tool batches, traces and session execution."""

import unittest

from core.state import TaskState


class TaskLifecycleTests(unittest.TestCase):
    def setUp(self):
        self.state = TaskState.create("read both", "simple", [])

    def test_unset_or_unknown_outcome_is_never_reported_as_success(self):
        self.assertEqual(self.state.outcome_status, "incomplete_evidence")
        self.state.metadata["task_outcome_status"] = "done"
        self.assertEqual(self.state.outcome_status, "incomplete_evidence")
        self.state.outcome_status = "failed"
        self.assertEqual(self.state.to_dict()["metadata"]["task_outcome_status"], "failed")

    def test_finalization_records_the_fallback_for_existing_metadata_readers(self):
        for raw in (None, "done", ""):
            with self.subTest(raw=raw):
                self.state.metadata["task_outcome_status"] = raw
                self.assertEqual(self.state.finalize_outcome(), "incomplete_evidence")
                self.assertEqual(self.state.metadata["task_outcome_status"], "incomplete_evidence")

    def test_preserve_distinct_terminal_states_when_reading_existing_metadata(self):
        for status in (
            "completed",
            "partially_completed",
            "failed",
            "stopped",
            "blocked",
            "incomplete_evidence",
        ):
            with self.subTest(status=status):
                self.state.metadata["task_outcome_status"] = status
                self.assertEqual(self.state.outcome_status, status)

    def test_count_unique_call_ids_but_all_pending_deliveries(self):
        self.state.begin_tool_batch(["a", "b", "a", ""])
        self.assertEqual(self.state.metadata["pending_tool_call_count"], 4)
        self.assertEqual(self.state.metadata["structured_tool_call_count"], 2)
        self.state.begin_tool_batch(["b", "c"])
        self.assertEqual(self.state.metadata["structured_tool_call_ids"], ["a", "b", "c"])
        self.assertEqual(self.state.metadata["pending_tool_call_count"], 2)
        self.state.begin_tool_batch([])
        self.assertEqual(self.state.metadata["structured_tool_call_count"], 3)
        self.assertEqual(self.state.metadata["pending_tool_call_count"], 0)
