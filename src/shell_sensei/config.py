"""TOML configuration persistence via platformdirs without storing secrets.

Model selection has no provider default. Resolution order is: explicit
``--model`` flag, then the saved config, then auto-detection from API-key
environment variables (first provider found wins), then no model at all.
"""

from __future__ import annotations

import contextlib
import json
import os
import sys
import tempfile
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import platformdirs

from shell_sensei.models import AppConfig, validate_model_name

if sys.version_info >= (3, 11):
    import tomllib
else:
    import tomli as tomllib  # type: ignore[import-not-found, unused-ignore]

ModelSource = Literal["flag", "config", "env"]

# Suggested model per provider, used only when auto-detecting from env vars.
# Model IDs checked against LiteLLM 1.112.2's bundled chat-model map.
# Gemini and Groq were additionally verified with synthetic live requests
# during the December 2026 product regression work.
SUGGESTED_MODELS: dict[str, str] = {
    "gemini": "gemini/gemini-3.5-flash-lite",
    "openai": "openai/gpt-4o-mini",
    "anthropic": "anthropic/claude-haiku-4-5",
    "groq": "groq/openai/gpt-oss-120b",
}

# Known provider -> API-key environment variable names (in preference order).
# Shared by auto-detection, doctor diagnostics, and setup hints.
PROVIDER_ENV_VARS: dict[str, tuple[str, ...]] = {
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

# Auto-detection order: (provider, env vars that select it). First found wins.
AUTO_DETECT_PROVIDERS: tuple[tuple[str, tuple[str, ...]], ...] = tuple(
    (provider, PROVIDER_ENV_VARS[provider])
    for provider in ("gemini", "openai", "anthropic", "groq")
)

AUTO_DETECT_ENV_VARS: tuple[str, ...] = tuple(
    var for _provider, env_vars in AUTO_DETECT_PROVIDERS for var in env_vars
)


@dataclass(frozen=True)
class ResolvedModel:
    """A model chosen by model resolution, with provenance for doctor/UI."""

    model: str
    source: ModelSource
    provider: str | None = None
    env_var: str | None = None


class ConfigError(ValueError):
    """Raised when configuration cannot be read, parsed, written, or validated."""


class TOMLDecodeFailure(ValueError):
    """Raised when a TOML file has invalid syntax or text encoding."""


def loads_toml(text: str) -> dict[str, Any]:
    """Parse TOML text using the repo's stdlib tomllib or tomli backend."""
    try:
        data = tomllib.loads(text)
    except tomllib.TOMLDecodeError as exc:
        raise TOMLDecodeFailure("Invalid TOML syntax.") from exc
    if not isinstance(data, dict):
        raise TOMLDecodeFailure("Invalid TOML syntax.")
    return data


def read_toml_file(path: Path) -> dict[str, Any]:
    """Read and parse a TOML file using the repo's stdlib tomllib or tomli backend."""
    try:
        text = path.read_bytes().decode("utf-8")
        return loads_toml(text)
    except (UnicodeDecodeError, TOMLDecodeFailure) as exc:
        raise TOMLDecodeFailure(f"Invalid TOML syntax in '{path}'.") from exc


def config_path() -> Path:
    """Return the OS-appropriate path to shell-sensei's config.toml."""
    return Path(platformdirs.user_config_dir("shell-sensei", appauthor=False)) / "config.toml"


def load_config(path: Path | None = None) -> AppConfig:
    """Load and validate AppConfig from TOML, returning a model-less config if absent."""
    target = path if path is not None else config_path()
    try:
        if not target.exists():
            return AppConfig()
        data = read_toml_file(target)
    except OSError as exc:
        reason = exc.strerror or type(exc).__name__
        raise ConfigError(f"Could not read config file '{target}': {reason}.") from exc
    except TOMLDecodeFailure as exc:
        raise ConfigError(
            f"Invalid TOML syntax in config file '{target}'. Fix or delete it and re-run."
        ) from exc

    try:
        config = AppConfig.model_validate(data)
        if config.model is not None:
            validate_model_name(config.model, environ=os.environ)
        return config
    except ValueError as exc:
        raise ConfigError(
            f"Invalid configuration in '{target}' (check: model). "
            "Use a model ID; API keys belong in environment variables."
        ) from exc


def save_config(config: AppConfig, path: Path | None = None) -> Path:
    """Persist AppConfig to TOML using JSON-escaped strings and an explicit no-secrets header."""
    if config.model is None:
        raise ConfigError(
            "Cannot save config without a model. "
            "Set one with: sensei config --model <provider/model>"
        )
    try:
        model = validate_model_name(config.model, environ=os.environ)
    except ValueError as exc:
        raise ConfigError(str(exc)) from exc
    target = path if path is not None else config_path()
    # JSON escapes quotes and backslashes; keep real Unicode for TOML.
    quoted_model = json.dumps(model, ensure_ascii=False)
    content = (
        "# shell-sensei config. API keys belong in environment variables, never here.\n"
        f"model = {quoted_model}\n"
    )
    staged: Path | None = None
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=target.parent, prefix=".config-", delete=False
        ) as temp:
            staged = Path(temp.name)
            temp.write(content)
        # Readers see either the old config or the complete new one.
        os.replace(staged, target)
        staged = None
    except OSError as exc:
        reason = exc.strerror or type(exc).__name__
        raise ConfigError(f"Could not write config file '{target}': {reason}.") from exc
    finally:
        if staged is not None:
            with contextlib.suppress(OSError):
                staged.unlink(missing_ok=True)
    return target


def provider_of(model: str) -> str | None:
    """Return the lowercased litellm provider prefix of a model string, if it has one."""
    if "/" not in model:
        return None
    return model.split("/", 1)[0].strip().lower() or None


def detect_provider_from_env(
    environ: Mapping[str, str] | None = None,
) -> tuple[str, str] | None:
    """Return (provider, env var) for the first auto-detectable key in the environment."""
    effective = os.environ if environ is None else environ
    for provider, env_vars in AUTO_DETECT_PROVIDERS:
        for var in env_vars:
            if effective.get(var, "").strip():
                return provider, var
    return None


def resolve_model(
    flag_model: str | None = None,
    config: AppConfig | None = None,
    *,
    environ: Mapping[str, str] | None = None,
) -> ResolvedModel | None:
    """Resolve the active model: flag > saved config > env auto-detection > None.

    Raises ValueError for an invalid or credential-bearing model. Returns None when no
    source provides a model; callers must not fall back to a hard-coded default.
    """
    effective = os.environ if environ is None else environ
    if flag_model is not None:
        resolved = validate_model_name(flag_model, environ=effective)
        return ResolvedModel(model=resolved, source="flag", provider=provider_of(resolved))

    if config is not None and config.model is not None:
        resolved = validate_model_name(config.model, environ=effective)
        return ResolvedModel(model=resolved, source="config", provider=provider_of(resolved))

    detected = detect_provider_from_env(effective)
    if detected is not None:
        provider, env_var = detected
        return ResolvedModel(
            model=SUGGESTED_MODELS[provider],
            source="env",
            provider=provider,
            env_var=env_var,
        )
    return None
