"""Bounded retries that preserve the current tool surface and accepted history."""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass
from dataclasses import replace as dataclass_replace
from datetime import datetime, timezone
from typing import Any

from core.initial_agent_turn import InitialAgentTurnResult, execute_initial_agent_turn
from core.message_validator import DUPLICATE_TOOL_CALL_ID, MISSING_TOOL_CALL_ID
from core.provider_retry_delay import compute_provider_retry_delay
from core.runtime_metrics import RuntimeMetrics

CALL_ID_FAILURES = {
    DUPLICATE_TOOL_CALL_ID: "模型返回了重复的工具调用 ID，这一批工具没有执行。",
    MISSING_TOOL_CALL_ID: "模型返回的工具调用缺少名称或 ID，这一批工具没有执行。",
}
CALL_ID_CORRECTION = (
    "The previous response had missing or duplicate tool call IDs. No calls in that response ran. "
    "Regenerate this turn with a unique non-empty ID for each structured tool call. "
    "Use only the supplied tools and do not repeat actions completed in earlier turns."
)


def with_correction(messages: list[dict[str, Any]], correction: str) -> list[dict[str, Any]]:
    """Only the retry sees the correction. Never echo a rejected call or its arguments."""
    return [*messages, {"role": "user", "content": correction}] if correction else messages


@dataclass(frozen=True)
class InitialAgentTurnExecution:
    result: InitialAgentTurnResult
    elapsed_ms: int
    attempt_count: int
    retry_count: int
    retry_reason: str
    attempt_records: tuple[dict[str, Any], ...] = ()
    retry_delay_ms: int = 0
    retry_delay_source: str = ""
    retry_wait_applied: bool = False
    retry_skipped_reason: str = ""


_INITIAL_AGENT_TURN_REPAIR = """The previous initial agent turn was rejected by Runtime.
Failure reason: {reason}
Error code: {error_code}

Retry the same initial agent turn using the same supplied tool schemas.

Return exactly one of:
1. A complete user-facing final answer when no tool is needed.
2. One or more real Structured ToolCalls using only the supplied tools.

Do not output XML, simulated ToolCalls, markdown tool blocks, or promises of future tool use.
Do not request capabilities outside the current access surface."""


def _execute_initial_agent_turn_with_retry(
    *,
    llm: Any,
    messages: list[dict[str, Any]],
    surface: Any,
    options: Any | None,
    metrics: RuntimeMetrics,
    model: str,
    sleep_fn: Callable[[float], None] = time.sleep,
    now_fn: Callable[[], datetime] | None = None,
    check_interrupted: Callable[[], None] | None = None,
    recover_overflow: Callable[[InitialAgentTurnResult], list[dict[str, Any]] | None] | None = None,
) -> InitialAgentTurnExecution:
    """Allow one model correction. Rebuilding the context never resets that limit."""

    correction = ""
    retry_reason = ""
    total_elapsed = 0
    total_retry_wait_ms = 0
    retry_delay_ms = 0
    retry_delay_source = ""
    retry_wait_applied = False
    retry_skipped_reason = ""
    current_now = now_fn or (lambda: datetime.now(timezone.utc))
    first_record_index = len(metrics.llm_calls_by_stage["initial_agent_turn"])
    result: InitialAgentTurnResult | None = None
    attempt = 0
    while True:
        attempt += 1
        if check_interrupted is not None:
            check_interrupted()
        result = execute_initial_agent_turn(
            llm=llm,
            messages=with_correction(messages, correction),
            surface=surface,
            options=options,
            metrics=metrics,
            model=model,
            attempt_index=attempt,
        )
        if check_interrupted is not None:
            check_interrupted()
        total_elapsed = sum(
            int(record.get("duration_ms") or 0)
            for record in metrics.llm_calls_by_stage["initial_agent_turn"][first_record_index:]
        )
        actual_attempt_count = len(metrics.llm_calls_by_stage["initial_agent_turn"][first_record_index:])
        result = dataclass_replace(
            result,
            attempt_count=actual_attempt_count,
            retry_count=max(0, actual_attempt_count - 1),
            repair_reason=retry_reason,
        )
        if result.mode != "terminal_failure":
            break
        if (
            result.failure_category == "provider"
            and result.error_code == "context_overflow"
            and recover_overflow is not None
        ):
            rebuilt = recover_overflow(result)
            recover_overflow = None
            if rebuilt is not None:
                messages = rebuilt
                continue
        if not result.retryable or correction:
            break
        if result.failure_category == "model_output":
            # A transient provider failure did not deliver a batch to validate.
            id_error = result.failure_reason in CALL_ID_FAILURES
            if retry_reason and not id_error:
                break
            retry_reason = result.failure_reason
            metrics.record_llm_retry_decision(
                stage="initial_agent_turn",
                attempt_index=attempt,
                delay_ms=0,
                source="model_output_repair",
                wait_applied=False,
            )
            correction = CALL_ID_CORRECTION if id_error else _INITIAL_AGENT_TURN_REPAIR.format(
                reason=result.failure_reason,
                error_code=result.error_code,
            )
            continue
        if result.failure_category == "provider" and not retry_reason:
            headers = dict(result.provider_metadata.get("response_headers") or {})
            delay = compute_provider_retry_delay(headers, now=current_now())
            retry_delay_ms = delay.requested_delay_ms
            retry_delay_source = delay.source
            retry_wait_applied = delay.should_retry_inline
            retry_skipped_reason = "" if delay.should_retry_inline else delay.reason
            metrics.record_llm_retry_decision(
                stage="initial_agent_turn",
                attempt_index=attempt,
                delay_ms=delay.requested_delay_ms,
                source=delay.source,
                wait_applied=delay.should_retry_inline,
                skipped_reason=retry_skipped_reason,
            )
            if not delay.should_retry_inline:
                result = dataclass_replace(
                    result,
                    retryable=False,
                    retry_delay_ms=delay.requested_delay_ms,
                    retry_delay_source=delay.source,
                    retry_wait_applied=False,
                    retry_skipped_reason=delay.reason,
                )
                break
            retry_reason = result.failure_reason
            sleep_fn(delay.applied_delay_ms / 1000)
            total_retry_wait_ms += delay.applied_delay_ms
            continue
        break
    assert result is not None
    if result.mode == "terminal_failure" and result.retryable and retry_reason:
        result = dataclass_replace(
            result,
            retryable=False,
            failure_reason="initial_agent_turn_retry_exhausted",
            repair_reason=retry_reason,
        )
    if result.mode == "terminal_failure":
        result = dataclass_replace(
            result,
            user_message=_initial_terminal_user_message(result),
            retry_delay_ms=retry_delay_ms,
            retry_delay_source=retry_delay_source,
            retry_wait_applied=retry_wait_applied,
            retry_skipped_reason=retry_skipped_reason,
        )
    attempt_records = tuple(
        dict(record) for record in metrics.llm_calls_by_stage["initial_agent_turn"][first_record_index:]
    )
    return InitialAgentTurnExecution(
        result,
        total_elapsed + total_retry_wait_ms,
        result.attempt_count,
        result.retry_count,
        retry_reason,
        attempt_records,
        retry_delay_ms,
        retry_delay_source,
        retry_wait_applied,
        retry_skipped_reason,
    )


def _initial_terminal_user_message(result: InitialAgentTurnResult) -> str:
    """Return a safe, deterministic user message for the actual failure class."""

    if result.failure_category == "model_output":
        return CALL_ID_FAILURES.get(result.error_code, "模型未能返回可执行的结构化结果，任务未执行。")
    long_retry_skipped = result.retry_skipped_reason == "provider_retry_delay_exceeds_inline_limit"
    if long_retry_skipped:
        if result.error_code == "rate_limit" or result.status_code == 429:
            return "模型服务当前请求受限，请稍后重新执行任务。"
        if result.error_code == "timeout" or result.status_code == 408:
            return "模型服务调用超时，请稍后重新执行任务。"
        if result.error_code == "connection_error":
            return "无法连接模型服务，请稍后重新执行任务。"
        if isinstance(result.status_code, int) and 500 <= result.status_code <= 599:
            return "模型服务暂时不可用，请稍后重新执行任务。"
        if result.failure_category == "provider":
            return "模型服务暂时不可用，请稍后重新执行任务。"
    messages = {
        "authentication_error": "模型服务认证失败，请检查 Provider 配置。",
        "configuration_error": "模型服务配置不可用，任务未执行。",
        "timeout": "模型服务连续调用超时，任务未执行。",
        "connection_error": "无法连接模型服务，任务未执行。",
        "rate_limit": "模型服务请求受限，任务未执行。",
    }
    if result.error_code in messages:
        return messages[result.error_code]
    if result.failure_category == "surface":
        return "当前工具面不可用，任务未执行。"
    if result.failure_category == "configuration":
        return "当前模型服务不支持所需能力，任务未执行。"
    return "模型服务连续调用失败，任务未执行。"
