"""Pydantic schemas for structured outputs and request traces."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class TriageResult(BaseModel):
    """Validated triage output returned by an LLM workflow."""

    model_config = ConfigDict(
        extra="forbid",
        strict=True,
    )

    category: Literal["billing", "auth", "infra", "general"]
    severity: Literal["low", "medium", "high"]
    summary: str = Field(min_length=1, max_length=240)
    needs_escalation: bool = False


class ModelResponse(BaseModel):
    """Raw model call response with token counts."""

    raw_content: str
    input_tokens: int = Field(ge=0)
    output_tokens: int = Field(ge=0)


class RequestTrace(BaseModel):
    """Per-request execution, fallback, token, and latency trace."""

    request_id: str = Field(min_length=1)
    model: str = Field(min_length=1)
    used_fallback: bool = False
    attempts: int = Field(ge=1)
    status: Literal["ok", "fallback_ok", "error"]
    input_tokens: int = Field(ge=0)
    output_tokens: int = Field(ge=0)
    latency_ms: float = Field(ge=0.0)
