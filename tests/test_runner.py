"""Tests for schema validation, retries, and fallback runner."""

import json
import pytest

from fde_01_2.runner import (
    OutputValidationError,
    RetryableModelError,
    WorkflowExecutionError,
    parse_triage_result,
    run_with_fallback_and_trace,
)
from fde_01_2.schemas import ModelResponse


def test_parse_triage_result_valid_and_rejects_extra_or_bad_types() -> None:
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

    with pytest.raises(OutputValidationError):
        parse_triage_result("not-json")

    extra_field_raw = json.dumps(
        {
            "category": "billing",
            "severity": "low",
            "summary": "Extra field should fail",
            "needs_escalation": False,
            "unexpected_key": 123,
        }
    )
    with pytest.raises(OutputValidationError) as exc_info:
        parse_triage_result(extra_field_raw)
    assert "unexpected_key" in str(exc_info.value)

    wrong_type_raw = json.dumps(
        {
            "category": "billing",
            "severity": "low",
            "summary": "Non-bool escalation should fail in strict mode",
            "needs_escalation": "yes",
        }
    )
    with pytest.raises(OutputValidationError):
        parse_triage_result(wrong_type_raw)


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


def test_fallback_used_after_primary_schema_failure_passes_feedback() -> None:
    seen_prompts: list[str] = []

    def primary(prompt_arg: str, _attempt: int) -> ModelResponse:
        seen_prompts.append(prompt_arg)
        return ModelResponse(
            raw_content='{"category": "infra"}',
            input_tokens=80,
            output_tokens=15,
        )

    def fallback(prompt_arg: str, _attempt: int) -> ModelResponse:
        seen_prompts.append(prompt_arg)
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
    assert "The previous response failed schema validation." in seen_prompts[1]


def test_retryable_error_keeps_original_prompt_without_schema_feedback() -> None:
    seen_prompts: list[str] = []

    def primary(prompt_arg: str, attempt: int) -> ModelResponse:
        seen_prompts.append(prompt_arg)
        if attempt == 1:
            raise RetryableModelError("Rate limited")
        return ModelResponse(
            raw_content=json.dumps(
                {
                    "category": "general",
                    "severity": "low",
                    "summary": "Transient rate limit recovered",
                    "needs_escalation": False,
                }
            ),
            input_tokens=50,
            output_tokens=25,
        )

    def fallback(_prompt: str, _attempt: int) -> ModelResponse:
        raise AssertionError("Fallback should not run when primary succeeds on retry")

    result, trace = run_with_fallback_and_trace(
        request_id="req-retry",
        prompt="Base prompt text",
        primary_model_name="primary-v1",
        primary_call=primary,
        fallback_model_name="fallback-v1",
        fallback_call=fallback,
        max_primary_attempts=2,
    )
    assert result.category == "general"
    assert trace.attempts == 2
    assert seen_prompts == ["Base prompt text", "Base prompt text"]


def test_non_retryable_error_propagates_immediately() -> None:
    call_count = 0

    def primary(_prompt: str, _attempt: int) -> ModelResponse:
        nonlocal call_count
        call_count += 1
        raise PermissionError("Invalid API key")

    def fallback(_prompt: str, _attempt: int) -> ModelResponse:
        raise AssertionError("Fallback should not run on non-retryable error")

    with pytest.raises(PermissionError):
        run_with_fallback_and_trace(
            request_id="req-auth-err",
            prompt="Check auth",
            primary_model_name="primary-v1",
            primary_call=primary,
            fallback_model_name="fallback-v1",
            fallback_call=fallback,
            max_primary_attempts=3,
        )

    assert call_count == 1


def test_both_models_fail_preserves_error_trace_even_on_unexpected_fallback_error() -> None:
    def primary(_prompt: str, _attempt: int) -> ModelResponse:
        raise RetryableModelError("Primary timed out")

    def fallback(_prompt: str, _attempt: int) -> ModelResponse:
        raise RuntimeError("Unexpected fallback bug")

    with pytest.raises(WorkflowExecutionError) as exc_info:
        run_with_fallback_and_trace(
            request_id="req-fail",
            prompt="Broken payload",
            primary_model_name="primary-v1",
            primary_call=primary,
            fallback_model_name="fallback-v1",
            fallback_call=fallback,
            max_primary_attempts=2,
        )

    err_trace = exc_info.value.trace
    assert err_trace.request_id == "req-fail"
    assert err_trace.status == "error"
    assert err_trace.used_fallback is True
    assert err_trace.attempts == 3
    assert err_trace.input_tokens == 0
    assert err_trace.output_tokens == 0
