"""Turn canonical messages and a local echo into ordered, widget-independent rows."""
from collections.abc import Callable, Iterator
from dataclasses import dataclass
import json
from typing import Literal

from tui.transcript_outcomes import presentation_messages


@dataclass(frozen=True)
class UserMessage:
    message: dict


@dataclass(frozen=True)
class Answer:
    text: str


@dataclass(frozen=True)
class AnswerMeta:
    text: str
    latest_turn: bool


@dataclass(frozen=True)
class ToolDetail:
    name: str
    status: str
    detail: str


@dataclass(frozen=True)
class Outcome:
    label: str
    role: Literal['warning', 'error']


TranscriptRow = UserMessage | Answer | AnswerMeta | ToolDetail | Outcome


def _answer_rows(message: dict, started: int | float | None, latest_turn: bool,
                 tr: Callable[[str], str]) -> Iterator[Answer | ToolDetail | AnswerMeta]:
    parts = (message.get('content', []) if message['type'] == 'assistant'
             else [{'type': 'text', 'text': message.get('text', '')}])
    if not parts:
        return
    has_text = False
    for part in parts:
        if part.get('type') == 'text' and part.get('text'):
            has_text = True
            yield Answer(part['text'])
        elif part.get('type') == 'tool':
            state = part.get('state', {})
            detail = json.dumps(state, ensure_ascii=False, indent=2)
            if len(detail) > 6000:
                detail = detail[:6000] + '\n' + tr('…（完整结果保存在会话记录中）')
            yield ToolDetail(part.get('name', tr('工具')), state.get('status', ''), detail)

    if not has_text or message.get('error') or message.get('finish') not in {'stop', 'length'}:
        return
    model = message.get('model')
    if isinstance(model, str) and model:
        completed = message.get('time', {}).get('completed')
        if isinstance(started, (int, float)) and isinstance(completed, (int, float)):
            model += f' · {max(0, completed - started) / 1000:.1f}s'
        yield AnswerMeta(model, latest_turn)


@dataclass(frozen=True)
class TranscriptContent:
    messages: list[dict]
    pending: dict | None

    @property
    def last_status(self) -> str | None:
        if self.messages and self.messages[-1].get('type') == 'run_status':
            return self.messages[-1].get('status')
        return None

    def rows(self, tr: Callable[[str], str]) -> Iterator[TranscriptRow]:
        """Prepare each row on demand, in the order it will be mounted."""
        last_user = max((i for i, item in enumerate(self.messages) if item.get('type') == 'user'), default=-1)
        started = None
        for index, message in enumerate(self.messages):
            kind = message.get('type')
            if kind == 'user':
                started = message.get('time', {}).get('created', message.get('time_created'))
                yield UserMessage(message)
            elif kind == 'run_status':
                if message.get('status') == 'interrupted':
                    yield Outcome(tr('已中断'), 'warning')
                else:
                    yield Outcome(tr('执行失败'), 'error')
            elif kind in {'assistant', 'synthetic'}:
                yield from _answer_rows(message, started, index >= last_user, tr)


def prepare_transcript(messages: list[dict], pending: dict | None = None) -> TranscriptContent:
    if pending is not None:
        # Check IDs before filtering. Even a hidden queue row acknowledges its local echo.
        pending_id = pending['id']
        if any(message.get('id') == pending_id for message in messages):
            pending = None
        else:
            messages = [*messages, pending]
    return TranscriptContent(presentation_messages(messages), pending)
