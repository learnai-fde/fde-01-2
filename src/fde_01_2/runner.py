"""Structured output parsing, bounded retries, and fallback runner."""

from __future__ import annotations

import json
import time
from typing import Callable

from pydantic import ValidationError

from fde_01_2.schemas import ModelResponse, RequestTrace, TriageResult

ModelCallable = Callable[[str, int], ModelResponse]


class RetryableModelError(Exception):
    """Transient provider or network failure."""


class OutputValidationError(Exception):
    """Model output could not be parsed or validated."""


class WorkflowExecutionError(RuntimeError):
    """Raised when primary and fallback calls fail, preserving the trace."""

    def __init__(self, message: str, trace: RequestTrace) -> None:
        super().__init__(message)
        self.trace = trace


def parse_triage_result(raw_content: str) -> TriageResult:
    """Parse raw JSON text and validate against TriageResult."""
    try:
        payload = json.loads(raw_content)
    except json.JSONDecodeError as exc:
        raise OutputValidationError("Model output was not valid JSON") from exc

    try:
        return TriageResult.model_validate(payload)
    except ValidationError as exc:
        issues = [
            f"{'.'.join(str(part) for part in error['loc'])}: {error['type']}"
            for error in exc.errors()
        ]
        raise OutputValidationError(
            "Schema validation failed: " + "; ".join(issues)
        ) from exc


def run_with_fallback_and_trace(
    request_id: str,
    prompt: str,
    primary_model_name: str,
    primary_call: ModelCallable,
    fallback_model_name: str,
    fallback_call: ModelCallable,
    max_primary_attempts: int = 2,
) -> tuple[TriageResult, RequestTrace]:
    """Execute primary call with bounded retries, falling back on failure."""
    if max_primary_attempts < 1:
        raise ValueError("max_primary_attempts must be at least 1")

    start = time.perf_counter()
    total_input_tokens = 0
    total_output_tokens = 0
    attempts = 0
    active_prompt = prompt

    for attempt in range(1, max_primary_attempts + 1):
        attempts = attempt
        try:
            resp = primary_call(active_prompt, attempt)
            total_input_tokens += resp.input_tokens
            total_output_tokens += resp.output_tokens
            parsed = parse_triage_result(resp.raw_content)
            elapsed_ms = (time.perf_counter() - start) * 1000.0
            trace = RequestTrace(
                request_id=request_id,
                model=primary_model_name,
                used_fallback=False,
                attempts=attempts,
                status="ok",
                input_tokens=total_input_tokens,
                output_tokens=total_output_tokens,
                latency_ms=elapsed_ms,
            )
            return parsed, trace
        except OutputValidationError as exc:
            active_prompt = (
                f"{prompt}\n\n"
                "The previous response failed schema validation. "
                f"Issues: {exc}. Return valid JSON matching TriageResult."
            )
        except RetryableModelError:
            active_prompt = prompt

    try:
        attempts += 1
        fb_resp = fallback_call(active_prompt, attempts)
        total_input_tokens += fb_resp.input_tokens
        total_output_tokens += fb_resp.output_tokens
        parsed = parse_triage_result(fb_resp.raw_content)
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        trace = RequestTrace(
            request_id=request_id,
            model=fallback_model_name,
            used_fallback=True,
            attempts=attempts,
            status="fallback_ok",
            input_tokens=total_input_tokens,
            output_tokens=total_output_tokens,
            latency_ms=elapsed_ms,
        )
        return parsed, trace
    except Exception as fb_exc:
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        error_trace = RequestTrace(
            request_id=request_id,
            model=fallback_model_name,
            used_fallback=True,
            attempts=attempts,
            status="error",
            input_tokens=total_input_tokens,
            output_tokens=total_output_tokens,
            latency_ms=elapsed_ms,
        )
        raise WorkflowExecutionError(
            "Both primary and fallback model calls failed",
            trace=error_trace,
        ) from fb_exc
