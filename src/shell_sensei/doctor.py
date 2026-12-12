"""Environment diagnostics for shell-sensei config, API keys, model reachability, and tools."""

from __future__ import annotations

import os
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from shell_sensei.config import (
    AUTO_DETECT_ENV_VARS,
    ConfigError,
    ResolvedModel,
    config_path,
    load_config,
    resolve_model,
)
from shell_sensei.context import detect_context
from shell_sensei.llm import LLMError, ping_model
from shell_sensei.models import AppConfig

CheckStatus = Literal["ok", "warn", "error"]

API_KEY_ENVS: dict[str, tuple[str, ...]] = {
    "gemini": ("GEMINI_API_KEY", "GOOGLE_API_KEY"),
    "google": ("GEMINI_API_KEY", "GOOGLE_API_KEY"),
    "openai": ("OPENAI_API_KEY",),
    "anthropic": ("ANTHROPIC_API_KEY",),
    "groq": ("GROQ_API_KEY",),
    "openrouter": ("OPENROUTER_API_KEY",),
    "deepseek": ("DEEPSEEK_API_KEY",),
    "mistral": ("MISTRAL_API_KEY",),
    "cohere": ("COHERE_API_KEY",),
    "xai": ("XAI_API_KEY",),
}


@dataclass(frozen=True)
class CheckResult:
    """Single diagnostic check outcome."""

    name: str
    status: CheckStatus
    detail: str


@dataclass(frozen=True)
class DoctorReport:
    """Aggregated diagnostics across config, API keys, model reachability, and environment."""

    config: AppConfig | None
    config_path: Path
    checks: tuple[CheckResult, ...]
    model: str | None = None
    model_source: str | None = None

    @property
    def ok(self) -> bool:
        """Return True iff no check failed with status 'error'."""
        return all(check.status != "error" for check in self.checks)


def api_key_envs_for_model(model: str) -> tuple[str, ...]:
    """Return known API-key environment variable names for a litellm provider/model string."""
    if "/" not in model:
        return ()
    provider = model.split("/", 1)[0].strip().lower()
    return API_KEY_ENVS.get(provider, ())


def key_setup_hint(model: str, shell: str) -> str:
    """Return a single-line shell command template (placeholder only) to set the API key env var."""
    envs = api_key_envs_for_model(model)
    if not envs:
        provider = (model.split("/", 1)[0] if "/" in model else model).strip() or "your provider"
        return (
            f"Set the {provider} API key environment variable in your shell "
            "(never in config), then run: sensei doctor"
        )

    var = envs[0]
    shell_lower = shell.strip().lower()
    if shell_lower == "fish":
        return f"set -x {var} 'YOUR_KEY_HERE'"
    if shell_lower == "powershell":
        return f'$env:{var}="YOUR_KEY_HERE"'
    if shell_lower == "cmd":
        return f"set {var}=YOUR_KEY_HERE"
    return f"export {var}='YOUR_KEY_HERE'"


def _redact_secret(text: str, secret: str) -> str:
    """Mask an API key value if a provider or test exception echoed it."""
    if len(secret) >= 6 and secret in text:
        return text.replace(secret, "[REDACTED]")
    return text


def _check_config(resolved_path: Path) -> tuple[AppConfig | None, CheckResult]:
    try:
        cfg = load_config(resolved_path)
    except ConfigError as exc:
        return None, CheckResult(name="config", status="error", detail=str(exc))
    saved = cfg.model or "(none saved)"
    return cfg, CheckResult(
        name="config",
        status="ok",
        detail=f"model={saved} ({resolved_path})",
    )


def _check_api_key(
    config: AppConfig | None, resolved: ResolvedModel | None
) -> tuple[str | None, CheckResult]:
    if config is None:
        return None, CheckResult(
            name="api_key",
            status="warn",
            detail="skipped: config could not be loaded",
        )

    if resolved is None:
        return None, CheckResult(
            name="api_key",
            status="error",
            detail=(
                "No model configured and no provider API key env var found "
                f"(looked for {', '.join(AUTO_DETECT_ENV_VARS)}). "
                "Run: sensei config --model <provider/model> or export a key env var."
            ),
        )

    expected_vars = api_key_envs_for_model(resolved.model)
    matched_var = next((var for var in expected_vars if os.environ.get(var, "").strip()), None)
    if matched_var is not None:
        if resolved.source == "env":
            detail = (
                f"detected {resolved.provider} from {matched_var} "
                f"(auto-detected: {matched_var} is set); suggested model {resolved.model}"
            )
        else:
            detail = f"{resolved.model} ({resolved.source}); {matched_var} is set"
        return matched_var, CheckResult(name="api_key", status="ok", detail=detail)

    if expected_vars:
        options = " or ".join(expected_vars)
        return None, CheckResult(
            name="api_key",
            status="error",
            detail=(
                f"No API key env var set for {resolved.model} (source: {resolved.source}): "
                f"set one of {options} (keys live in env vars, never in config)"
            ),
        )

    return None, CheckResult(
        name="api_key",
        status="warn",
        detail=(f"Unknown provider in model '{resolved.model}': set that provider API key env var"),
    )


def _check_model(
    config: AppConfig | None,
    resolved: ResolvedModel | None,
    matched_var: str | None,
    ping: Callable[[str], None] | None,
) -> CheckResult:
    if config is None:
        return CheckResult(
            name="model",
            status="warn",
            detail="skipped: config could not be loaded",
        )
    if resolved is None:
        return CheckResult(
            name="model",
            status="warn",
            detail="skipped: no model resolved (no saved config and no provider API key env var)",
        )
    if matched_var is None:
        return CheckResult(
            name="model",
            status="warn",
            detail="skipped: no API key env var found",
        )

    ping_fn = ping if ping is not None else ping_model
    secret = os.environ.get(matched_var, "")
    try:
        ping_fn(resolved.model)
    except LLMError as exc:
        return CheckResult(
            name="model",
            status="error",
            detail=_redact_secret(str(exc), secret),
        )
    except Exception as exc:
        return CheckResult(
            name="model",
            status="error",
            detail=f"Model check failed ({type(exc).__name__}).",
        )
    return CheckResult(
        name="model",
        status="ok",
        detail=f"{resolved.model} responded (source: {resolved.source})",
    )


def _check_environment() -> CheckResult:
    ctx = detect_context()
    tools = ", ".join(ctx.tools) if ctx.tools else "none detected"
    return CheckResult(
        name="environment",
        status="ok",
        detail=f"{ctx.os} · {ctx.shell} · cwd={ctx.cwd} · tools: {tools}",
    )


def run_doctor(
    config_path_override: Path | None = None,
    *,
    ping: Callable[[str], None] | None = None,
    model_override: str | None = None,
) -> DoctorReport:
    """Run all diagnostic checks without logging secrets or pinging without credentials.

    The active model follows the standard resolution order (override > saved
    config > env auto-detection); the report shows which provider won and why.
    """
    resolved_path = config_path_override if config_path_override is not None else config_path()
    cfg, config_check = _check_config(resolved_path)
    try:
        resolved = resolve_model(model_override, cfg)
    except ValueError:
        resolved = None
    matched_var, api_key_check = _check_api_key(cfg, resolved)
    model_check = _check_model(cfg, resolved, matched_var, ping)
    env_check = _check_environment()
    return DoctorReport(
        config=cfg,
        config_path=resolved_path,
        checks=(config_check, api_key_check, model_check, env_check),
        model=resolved.model if resolved is not None else None,
        model_source=resolved.source if resolved is not None else None,
    )


def format_report(report: DoctorReport) -> str:
    """Format a DoctorReport as human-readable plain text."""
    lines = ["shell-sensei doctor"]
    for check in report.checks:
        lines.append(f"[{check.status}] {check.name}: {check.detail}")
    error_count = sum(1 for check in report.checks if check.status == "error")
    if error_count == 0:
        lines.append("doctor: ok")
    else:
        lines.append(f"doctor: found {error_count} error(s) - fix the errors above")
    return "\n".join(lines)
