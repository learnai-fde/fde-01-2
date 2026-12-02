"""Tests for trace formatting and batch summary metrics."""

import json
import logging

from fde_01_2.schemas import RequestTrace
from fde_01_2.tracing import log_request_trace, summarize_trace_batch


def test_log_request_trace_emits_structured_json(caplog) -> None:
    logger = logging.getLogger("fde_01_2.test")
    logger.setLevel(logging.INFO)
    trace = RequestTrace(
        request_id="req-10",
        model="primary-v1",
        used_fallback=False,
        attempts=1,
        status="ok",
        input_tokens=50,
        output_tokens=20,
        latency_ms=12.345,
    )

    with caplog.at_level(logging.INFO, logger="fde_01_2.test"):
        line = log_request_trace(logger, trace)

    decoded = json.loads(line)
    assert decoded["request_id"] == "req-10"
    assert decoded["latency_ms"] == 12.35


def test_summarize_trace_batch_empty_and_mixed() -> None:
    empty_summary = summarize_trace_batch([])
    assert empty_summary["total_requests"] == 0
    assert empty_summary["fallback_count"] == 0
    assert empty_summary["avg_latency_ms"] == 0.0
    assert empty_summary["p95_latency_ms"] == 0.0

    traces = [
        RequestTrace(
            request_id=f"req-{i}",
            model="primary-v1" if i < 19 else "fallback-v1",
            used_fallback=(i == 19),
            attempts=1 if i < 19 else 3,
            status="ok" if i < 19 else "fallback_ok",
            input_tokens=10,
            output_tokens=5,
            latency_ms=float((i + 1) * 10),
        )
        for i in range(20)
    ]

    summary = summarize_trace_batch(traces)
    assert summary["total_requests"] == 20
    assert summary["fallback_count"] == 1
    assert summary["total_input_tokens"] == 200
    assert summary["total_output_tokens"] == 100
    assert summary["avg_latency_ms"] == 105.0
    assert summary["p95_latency_ms"] == 190.0
