"""Tests for schema validation, retries, and fallback runner."""

import json
import pytest

from fde_01_2.runner import parse_triage_result, run_with_fallback_and_trace
from fde_01_2.schemas import ModelResponse


def test_parse_triage_result_valid_and_invalid() -> None:
    valid_raw = json.dumps(
        {
            "category": "billing",
            "severity": "high",
            "summary": "Duplicate invoice charge reported by customer",
            "needs_escalation": True,
        }
    )
    parsed = parse_triage_result(valid_raw)
    assert parsed.category == "billing"
    assert parsed.needs_escalation is True

    with pytest.raises(ValueError):
        parse_triage_result("not-json")

    invalid_category = json.dumps(
        {
            "category": "unknown_cat",
            "severity": "low",
            "summary": "Bad category",
            "needs_escalation": False,
        }
    )
    with pytest.raises(ValueError):
        parse_triage_result(invalid_category)


def test_primary_succeeds_without_fallback() -> None:
    def primary(_prompt: str, _attempt: int) -> ModelResponse:
        return ModelResponse(
            raw_content=json.dumps(
                {
                    "category": "auth",
                    "severity": "medium",
                    "summary": "Token refresh failure on login",
                    "needs_escalation": False,
                }
            ),
            input_tokens=100,
            output_tokens=40,
        )

    def fallback(_prompt: str, _attempt: int) -> ModelResponse:
        raise AssertionError("Fallback should not be called when primary succeeds")

    result, trace = run_with_fallback_and_trace(
        request_id="req-1",
        prompt="User cannot log in",
        primary_model_name="primary-v1",
        primary_call=primary,
        fallback_model_name="fallback-v1",
        fallback_call=fallback,
        max_primary_attempts=2,
    )
    assert result.category == "auth"
    assert trace.used_fallback is False
    assert trace.status == "ok"
    assert trace.attempts == 1
    assert trace.input_tokens == 100
    assert trace.output_tokens == 40


def test_fallback_used_after_primary_schema_failure() -> None:
    def primary(_prompt: str, _attempt: int) -> ModelResponse:
        return ModelResponse(
            raw_content='{"category": "infra"}',
            input_tokens=80,
            output_tokens=15,
        )

    def fallback(_prompt: str, _attempt: int) -> ModelResponse:
        return ModelResponse(
            raw_content=json.dumps(
                {
                    "category": "infra",
                    "severity": "high",
                    "summary": "Queue worker backlog spiking",
                    "needs_escalation": True,
                }
            ),
            input_tokens=90,
            output_tokens=45,
        )

    result, trace = run_with_fallback_and_trace(
        request_id="req-2",
        prompt="Queue lag alert",
        primary_model_name="primary-v1",
        primary_call=primary,
        fallback_model_name="fallback-v1",
        fallback_call=fallback,
        max_primary_attempts=2,
    )
    assert result.needs_escalation is True
    assert trace.used_fallback is True
    assert trace.status == "fallback_ok"
    assert trace.model == "fallback-v1"
    assert trace.attempts == 3
    assert trace.input_tokens == 250
    assert trace.output_tokens == 75
