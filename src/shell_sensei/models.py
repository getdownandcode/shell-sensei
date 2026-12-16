"""Core Pydantic data models for shell-sensei."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator

RiskLevel = Literal["safe", "caution", "blocked"]


class Context(BaseModel):
    """Runtime environment details passed to the LLM and safety gate."""

    os: str
    shell: str
    cwd: str
    tools: list[str] = Field(default_factory=list)


class CommandSuggestion(BaseModel):
    """Structured command proposal returned by the LLM."""

    command: str | None = None
    explanation: str
    reads_only: bool
    clarification: str | None = None
    flag_breakdown: list[str] | None = None

    @field_validator("command")
    @classmethod
    def _validate_single_line(cls, value: str | None) -> str | None:
        """Reject multi-line commands: the model proposes exactly one command."""
        if value is not None and ("\n" in value or "\r" in value):
            raise ValueError("command must be a single line")
        return value


class Verdict(BaseModel):
    """Deterministic safety classification for a shell command."""

    level: RiskLevel
    reasons: list[str] = Field(default_factory=list)
    touches_sensitive_data: bool = False


class ExecutionResult(BaseModel):
    """Captured result from executing a shell command."""

    returncode: int
    stdout: str
    stderr: str
    combined_output: str
    timed_out: bool = False
    interrupted: bool = False
    truncated: bool = False


class AppConfig(BaseModel):
    """Non-secret configuration persisted to TOML; API keys stay in environment variables.

    ``model`` is None when the user has not saved one and no provider has been
    selected yet; resolution then falls back to env-var auto-detection.
    """

    model: str | None = None

    @field_validator("model", mode="before")
    @classmethod
    def _validate_model(cls, value: Any) -> Any:
        if value is None:
            return None
        if isinstance(value, str):
            stripped = value.strip()
            if not stripped:
                raise ValueError("model must not be empty")
            return stripped
        return value
