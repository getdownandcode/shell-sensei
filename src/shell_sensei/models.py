"""Core Pydantic data models for shell-sensei."""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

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
    text = text.replace("\u2019", "'").replace("\u2018", "'")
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

    model_config = ConfigDict(hide_input_in_errors=True)

    kind: Literal["command", "clarification", "refusal", "no_command"] | None = None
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

    @model_validator(mode="after")
    def _validate_kind(self) -> CommandSuggestion:
        """Check explicit response tags without breaking older untagged providers."""
        if self.kind is None:
            return self
        if self.kind == "command":
            if not self.command or not self.command.strip() or self.clarification is not None:
                raise ValueError("command kind requires a command and null clarification")
        elif self.command is not None:
            raise ValueError("non-command kind requires null command")
        elif self.kind == "clarification":
            if not self.clarification or not self.clarification.strip():
                raise ValueError("clarification kind requires clarification text")
        elif self.clarification is not None:
            raise ValueError("refusal or no_command kind requires null clarification")
        return self


class ClarificationContext(BaseModel):
    """In-memory state for one pending interactive clarification question."""

    original_request: str
    answers: list[str] = Field(default_factory=list)
    question: str


def classify_no_command(suggestion: CommandSuggestion) -> NoCommandKind:
    """Classify a no-command response consistently for both CLI and benchmark.

    Prefer the validated kind; legacy untagged replies still use text heuristics.
    """
    if suggestion.kind is not None and suggestion.kind != "command":
        return suggestion.kind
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


# Model IDs may be long, pinned identifiers. Unlike shell/output redaction,
# validation here matches only recognisable credentials and never guesses
# credentials from arbitrary long strings or punctuation.
_MODEL_SECRET_RE = re.compile(
    r"(?i)(?:"
    r"(?<![a-z0-9_-])(?:sk-|gsk_|hf_|nvapi-|gh[pousr]_|github_pat_|xox[baprs]-)[a-z0-9_-]{10,}"
    r"|\b(?:AKIA|ASIA)[0-9A-Z]{16}\b"
    r"|\bAIza[a-z0-9_-]{20,}"
    r"|\beyJ[a-z0-9_-]{8,}\.[a-z0-9_-]{8,}\.[a-z0-9_-]{8,}"
    r"|\bBearer\s+\S+"
    r"|\b(?:api[_-]?key|access[_-]?token|token|password|passwd|secret|authorization)\s*[=:]"
    r"|\b[a-z][a-z0-9+.-]*://[^/\s?#]+@"
    r")"
)
_MODEL_SECRET_ENV_MARKERS = (
    "API_KEY",
    "APIKEY",
    "TOKEN",
    "SECRET",
    "PASSWORD",
    "PASSWD",
    "ACCESS_KEY",
)


def validate_model_name(value: str, *, environ: Mapping[str, str] | None = None) -> str:
    """Normalize a printable, non-secret model ID without network/provider assumptions."""
    message = "Invalid model name; use a model ID and keep API keys in environment variables."
    # Check before trimming, so leading/trailing terminal controls cannot be hidden.
    if not isinstance(value, str) or (value and not value.isprintable()):
        raise ValueError(message)
    model = value.strip()
    if not model:
        raise ValueError("Model name must not be empty")
    if _MODEL_SECRET_RE.search(model):
        raise ValueError(message)
    if environ is not None:
        for name, value_in_env in environ.items():
            upper_name = name.upper()
            if not (
                upper_name.endswith("_KEY")
                or any(marker in upper_name for marker in _MODEL_SECRET_ENV_MARKERS)
            ):
                continue
            secret = value_in_env.strip()
            if not secret:
                continue
            # Short fixture values must not falsely classify normal model names;
            # an exact match is always suspect, including a short key.
            if model == secret or (len(secret) >= 6 and secret in model):
                raise ValueError(message)
    return model


class AppConfig(BaseModel):
    """Non-secret configuration persisted to TOML; API keys stay in environment variables.

    ``model`` is None when the user has not saved one and no provider has been
    selected yet; resolution then falls back to env-var auto-detection.
    """

    model_config = ConfigDict(hide_input_in_errors=True)
    model: str | None = None

    @field_validator("model", mode="before")
    @classmethod
    def _validate_model(cls, value: Any) -> Any:
        if value is None:
            return None
        return validate_model_name(value)
