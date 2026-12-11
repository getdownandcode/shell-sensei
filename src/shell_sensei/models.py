"""Core Pydantic data models for shell-sensei."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, field_validator

DEFAULT_MODEL = "gemini/gemini-3.5-flash-lite"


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


class Verdict(BaseModel):
    """Deterministic safety classification for a shell command."""

    level: Literal["safe", "caution", "blocked"]
    reasons: list[str] = Field(default_factory=list)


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
    """Non-secret configuration persisted to TOML; API keys stay in environment variables."""

    model: str = Field(default=DEFAULT_MODEL, min_length=1)

    @field_validator("model")
    @classmethod
    def _validate_non_blank_model(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("model must not be empty")
        return stripped
