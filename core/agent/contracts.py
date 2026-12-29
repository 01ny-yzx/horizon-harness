"""Request and turn data passed between the runtime stages."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from core.initial_tool_surface import InitialToolSurfaceDecision
from core.memory_reference_guidance import MemoryReferenceGuidance
from core.request_guidance import RequestGuidance, RequestGuidanceTransition
from core.runtime_metrics import RuntimeMetrics
from core.state import TaskState
from core.tool_schema_scope import ToolScopeBudgetDecision
from core.trace import AgentTrace


@dataclass(frozen=True)
class AppliedToolOutcome:
    terminal: bool
    final_answer: str = ""
    kind: str = ""


@dataclass(frozen=True)
class Guidance:
    request: RequestGuidance
    transition: RequestGuidanceTransition
    references: MemoryReferenceGuidance

    @property
    def memory_used(self) -> bool:
        return self.request.persistent_guidance_included or self.references.available

    def update_summary(self, summary: dict[str, Any]) -> None:
        summary.update(
            instruction_context_included=self.request.root_instruction_included,
            persistent_guidance_included=self.request.persistent_guidance_included,
            persistent_reference_context_included=self.references.available,
            persistent_context_included=self.memory_used,
        )


@dataclass(frozen=True)
class RunContext:
    user_input: str
    project_root: Path
    state: TaskState
    trace: AgentTrace
    metrics: RuntimeMetrics
    surface: InitialToolSurfaceDecision
    guidance: Guidance


@dataclass(frozen=True)
class PendingTurn:
    """The initial provider response already owns its open session step."""

    message: Any
    assistant_id: str


@dataclass(frozen=True)
class ToolScope:
    schemas: list[dict[str, Any]]
    names: list[str]
    capabilities: dict[str, Any]
    budget: ToolScopeBudgetDecision


@dataclass(frozen=True)
class RejectedTurn:
    """A provider response that could not be repaired and must never enter history."""

    error_code: str
    user_message: str


@dataclass(frozen=True)
class AssistantTurn:
    message: Any
    assistant_id: str
    provider_metadata: dict[str, Any]
    finish_reason: str
    has_raw_tool_text: bool
    tools: ToolScope
    system_paths: tuple[str, ...]
    visible_paths: set[str]
