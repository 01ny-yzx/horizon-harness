from __future__ import annotations

import json
import os
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.memory import Memory
from providers.mock import MockProvider, assistant_message
from core.finalization_path import (
    FinalAnswerPathDecision,
    record_final_answer_path_once,
)
from core.loop import AgentLoop
from core.trace import AgentTrace


def test_final_answer_path_is_recorded_once() -> None:
    trace = AgentTrace("task-smoke", "structured smoke", "simple")
    decision = FinalAnswerPathDecision(
        path="llm_final",
        trigger="observation_completion",
        outcome_kind="terminal_success",
        tool="sample_tool",
        tools_disabled=True,
        snapshot_hash="snapshot-smoke",
    )
    assert record_final_answer_path_once(trace, 1, decision) is True
    assert record_final_answer_path_once(trace, 1, decision) is False
    assert sum(event.event_type == "final_answer_path" for event in trace.events) == 1
    assert trace.events[-1].data["snapshot_hash"] == "snapshot-smoke"


def test_continuation_prose_is_final() -> None:
    call = SimpleNamespace(
        id="call_status",
        function=SimpleNamespace(name="get_workspace_status", arguments="{}"),
    )
    provider = MockProvider(responses=[
        assistant_message("", [call]),
        assistant_message("Workspace inspected."),
    ])
    with TemporaryDirectory() as temp, patch.dict(os.environ, {"HORIZON_USER_DATA_ROOT": temp}):
        agent = AgentLoop(provider, Memory())
        assert agent.run("Inspect this workspace") == "Workspace inspected."
        payload = json.loads(Path(agent.last_trace_path).read_text(encoding="utf-8"))
    assert [call["options"].stage for call in provider.calls] == ["initial_agent_turn", "agent_continuation"]
    events = payload["events"]
    assert any(e["event_type"] == "agent_continuation_result"
               and e.get("data", {}).get("direct_agent_prose_adopted") for e in events)
    assert sum(e["event_type"] == "final" for e in events) == 1
    assert not any(e["event_type"] in {"terminal_responder_llm", "emergency_finalization_started",
                                      "isolated_terminal_synthesis_output"} for e in events)


def main() -> None:
    test_final_answer_path_is_recorded_once()
    test_continuation_prose_is_final()
    print("smoke_final_answer_path_consistency ok")


if __name__ == "__main__":
    main()
