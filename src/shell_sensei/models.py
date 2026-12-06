"""Core Pydantic data models for shell-sensei."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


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
