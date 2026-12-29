"""Canonical history, local echoes and queue visibility before Textual rendering."""
import unittest

from tui.transcript_outcomes import presentation_messages
from tui.transcript_rows import Answer, AnswerMeta, Outcome, ToolDetail, UserMessage, prepare_transcript


class TranscriptRowsTests(unittest.TestCase):
    def test_pending_queue_does_not_split_a_turn_or_duplicate_its_failure(self):
        user = {'type': 'user', 'text': 'first'}
        queued = {'type': 'user', 'text': 'next', 'delivery': 'queue', 'delivery_state': 'pending'}
        outcome = {'type': 'run_status', 'status': 'interrupted'}
        diagnostic = {'type': 'synthetic', 'text': '模型服务调用失败，任务未执行。'}
        self.assertEqual(presentation_messages([user, diagnostic, queued, outcome]), [user, outcome])
        admitted = {**queued, 'delivery_state': 'admitted'}
        self.assertEqual(presentation_messages([admitted]), [admitted])

    def test_local_echo_survives_until_matching_id_even_if_text_is_identical(self):
        local = {'type': 'user', 'id': 'new', 'text': 'repeat'}
        messages = [{**local, 'id': 'previous'}]
        view = prepare_transcript(messages, local)
        self.assertIs(view.pending, local)
        self.assertEqual(list(view.rows(str)), [UserMessage(messages[0]), UserMessage(local)])
        self.assertEqual(len(messages), 1)
        accepted = {**local, 'text': 'canonical'}
        view = prepare_transcript([accepted], local)
        self.assertIsNone(view.pending)
        self.assertEqual(list(view.rows(str)), [UserMessage(accepted)])

    def test_queued_acknowledgement_clears_echo_before_queue_filtering(self):
        local = {'type': 'user', 'id': 'new', 'text': 'pending'}
        queued = {**local, 'delivery': 'queue', 'delivery_state': 'pending'}
        view = prepare_transcript([queued], local)
        self.assertIsNone(view.pending)
        self.assertEqual(list(view.rows(str)), [])

    def test_metadata_uses_each_turn_start_and_identifies_the_current_turn(self):
        answer = {'type': 'assistant', 'finish': 'length', 'model': 'test', 'time': {'completed': 3600},
                  'content': [{'type': 'text', 'text': 'done'}]}
        view = prepare_transcript([
            {'type': 'user', 'time_created': 1100}, answer,
            {'type': 'user', 'time': {'created': 3800}}, answer,
        ])
        metadata = [row for row in view.rows(str) if isinstance(row, AnswerMeta)]
        self.assertEqual(metadata, [AnswerMeta('test · 2.5s', False), AnswerMeta('test · 0.0s', True)])

    def test_tool_preview_is_limited_without_changing_the_durable_record(self):
        state = {'status': 'completed', 'result': '好' * 7000}
        view = prepare_transcript([{'type': 'assistant', 'model': 'test', 'finish': 'stop',
                                    'content': [{'type': 'tool', 'state': state}]},
                                   {'type': 'synthetic', 'text': 'report'}])
        tool, report = view.rows(str)
        self.assertIsInstance(tool, ToolDetail)
        self.assertEqual((tool.name, tool.status), ('工具', 'completed'))
        preview, notice = tool.detail.rsplit('\n', 1)
        self.assertEqual(len(preview), 6000)
        self.assertIn('好', preview)
        self.assertIn('完整结果', notice)
        self.assertEqual(state['result'], '好' * 7000)
        self.assertEqual(report, Answer('report'))

    def test_only_the_final_status_can_replace_live_activity(self):
        failed = {'type': 'assistant', 'content': [], 'error': {'message': 'hidden'}}
        view = prepare_transcript([failed])
        self.assertEqual(view.last_status, 'failed')
        self.assertEqual(list(view.rows(str)), [Outcome('执行失败', 'error')])
        self.assertIsNone(prepare_transcript([failed, {'type': 'user'}]).last_status)
