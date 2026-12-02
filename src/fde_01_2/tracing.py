"""Structured trace formatting and batch summary helpers."""

from __future__ import annotations

import json
import logging
import math

from fde_01_2.schemas import RequestTrace


def log_request_trace(logger: logging.Logger, trace: RequestTrace) -> str:
    """Emit a structured JSON trace line without raw secrets or payloads."""
    payload = {
        "request_id": trace.request_id,
        "model": trace.model,
        "used_fallback": trace.used_fallback,
        "attempts": trace.attempts,
        "status": trace.status,
        "input_tokens": trace.input_tokens,
        "output_tokens": trace.output_tokens,
        "latency_ms": round(trace.latency_ms, 2),
    }
    line = json.dumps(payload, sort_keys=True)
    logger.info(line)
    return line


def summarize_trace_batch(traces: list[RequestTrace]) -> dict[str, float | int]:
    """Summarize counts, tokens, average latency, and p95 latency across traces."""
    if not traces:
        return {
            "total_requests": 0,
            "fallback_count": 0,
            "total_input_tokens": 0,
            "total_output_tokens": 0,
            "avg_latency_ms": 0.0,
            "p95_latency_ms": 0.0,
        }

    total_requests = len(traces)
    fallback_count = sum(1 for t in traces if t.used_fallback)
    total_input_tokens = sum(t.input_tokens for t in traces)
    total_output_tokens = sum(t.output_tokens for t in traces)
    latencies = sorted(t.latency_ms for t in traces)

    avg_latency_ms = sum(latencies) / total_requests
    p95_index = max(0, math.ceil(0.95 * total_requests) - 1)
    p95_latency_ms = latencies[p95_index]

    return {
        "total_requests": total_requests,
        "fallback_count": fallback_count,
        "total_input_tokens": total_input_tokens,
        "total_output_tokens": total_output_tokens,
        "avg_latency_ms": avg_latency_ms,
        "p95_latency_ms": p95_latency_ms,
    }
