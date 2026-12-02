"""Module 01.2: Structured Outputs, Fallbacks & Basic Tracing."""

from fde_01_2.runner import (
    WorkflowExecutionError,
    parse_triage_result,
    run_with_fallback_and_trace,
)
from fde_01_2.schemas import ModelResponse, RequestTrace, TriageResult
from fde_01_2.tracing import log_request_trace, summarize_trace_batch

__all__ = [
    "ModelResponse",
    "RequestTrace",
    "TriageResult",
    "WorkflowExecutionError",
    "log_request_trace",
    "parse_triage_result",
    "run_with_fallback_and_trace",
    "summarize_trace_batch",
]
