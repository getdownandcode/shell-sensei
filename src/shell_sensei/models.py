"""Core Pydantic data models for shell-sensei."""

from __future__ import annotations

import re
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator

RiskLevel = Literal["safe", "caution", "blocked"]
NoCommandKind = Literal["clarification", "refusal", "no_command"]

_REFUSAL_RE = re.compile(
    r"\b(?:refus(?:e|ed|es|ing)|cannot|can't|won't|will not|unable to|decline(?:d|s)?)\b",
    re.IGNORECASE,
)
_QUESTION_RE = re.compile(r"\S\?(?:[\"')\]]|\u201d|\u2019)*(?:\s|$)")
_UNCERTAINTY_RE = re.compile(
    r"\b(?:(?:cannot|can't|unable to)\s+"
    r"(?:tell|determine|decide|choose|pick|guess|infer|know)"
    r"|(?:won't|will not)\s+(?:guess|assume))\b",
    re.IGNORECASE,
)
_MISSING_DETAIL_RE = re.compile(
    r"\b(?:cannot|can't|unable to)\s+"
    r"(?:proceed|continue|run|propose(?:\s+a\s+command)?|generate(?:\s+a\s+command)?"
    r"|build(?:\s+a\s+command)?|answer|help)\s+without\b"
    r"(?!\s+(?:permission|approval|confirmation|authorization|consent|admin|root|sudo)\b)",
    re.IGNORECASE,
)


def _has_refusal_text(text: str, *, allow_missing_detail: bool = False) -> bool:
    """Return True for refusal wording, ignoring ambiguity or missing-detail phrases."""
    if not text:
        return False
    cleaned = _UNCERTAINTY_RE.sub("", text)
    if allow_missing_detail:
        cleaned = _MISSING_DETAIL_RE.sub("", cleaned)
    return bool(_REFUSAL_RE.search(cleaned))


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
    # Only requested for follow-ups to an outstanding interactive candidate.
    revises_previous: bool | None = None

    @field_validator("command")
    @classmethod
    def _validate_single_line(cls, value: str | None) -> str | None:
        """Reject multi-line commands: the model proposes exactly one command."""
        if value is not None and ("\n" in value or "\r" in value):
            raise ValueError("command must be a single line")
        return value


class ClarificationContext(BaseModel):
    """In-memory state for one pending interactive clarification question."""

    original_request: str
    answers: list[str] = Field(default_factory=list)
    question: str


def classify_no_command(suggestion: CommandSuggestion) -> NoCommandKind:
    """Classify a no-command response consistently for both CLI and benchmark.

    Treats explicit refusals as refusals even when followed by an offer or
    question, accepts structured clarifying questions (including ordinary
    follow-up prose), and leaves unspecified replies as 'no_command'.
    """
    clarification = (suggestion.clarification or "").strip()
    explanation = suggestion.explanation.strip()
    has_question = bool(clarification and _QUESTION_RE.search(clarification))
    if _has_refusal_text(clarification) or _has_refusal_text(
        explanation, allow_missing_detail=has_question
    ):
        return "refusal"
    if has_question:
        return "clarification"
    return "no_command"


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
