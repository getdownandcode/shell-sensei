"""TOML configuration persistence via platformdirs without storing secrets.

Model selection has no provider default. Resolution order is: explicit
``--model`` flag, then the saved config, then auto-detection from API-key
environment variables (first provider found wins), then no model at all.
"""

from __future__ import annotations

import json
import os
import sys
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import platformdirs
from pydantic import ValidationError

from shell_sensei.models import AppConfig

if sys.version_info >= (3, 11):
    import tomllib
else:
    import tomli as tomllib  # type: ignore[import-not-found, unused-ignore]

ModelSource = Literal["flag", "config", "env"]

# Suggested model per provider, used only when auto-detecting from env vars.
# Each id was verified on 2026-12-12 against the bundled model map of the
# installed litellm (1.112.2) via ``litellm.get_model_info`` returning
# ``mode="chat"``; no live calls were made (no keys in the audit environment).
SUGGESTED_MODELS: dict[str, str] = {
    "gemini": "gemini/gemini-2.5-flash",
    "openai": "openai/gpt-4o-mini",
    "anthropic": "anthropic/claude-haiku-4-5",
    "groq": "groq/openai/gpt-oss-20b",
}

# Auto-detection order: (provider, env vars that select it). First found wins.
AUTO_DETECT_PROVIDERS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("gemini", ("GEMINI_API_KEY", "GOOGLE_API_KEY")),
    ("openai", ("OPENAI_API_KEY",)),
    ("anthropic", ("ANTHROPIC_API_KEY",)),
    ("groq", ("GROQ_API_KEY",)),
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


def config_path() -> Path:
    """Return the OS-appropriate path to shell-sensei's config.toml."""
    return Path(platformdirs.user_config_dir("shell-sensei", appauthor=False)) / "config.toml"


def load_config(path: Path | None = None) -> AppConfig:
    """Load and validate AppConfig from TOML, returning a model-less config if absent."""
    target = path if path is not None else config_path()
    try:
        if not target.exists():
            return AppConfig()
        with target.open("rb") as fh:
            data = tomllib.load(fh)
    except OSError as exc:
        reason = exc.strerror or type(exc).__name__
        raise ConfigError(f"Could not read config file '{target}': {reason}.") from exc
    except (tomllib.TOMLDecodeError, UnicodeDecodeError) as exc:
        raise ConfigError(
            f"Invalid TOML syntax in config file '{target}'. Fix or delete it and re-run."
        ) from exc

    try:
        return AppConfig.model_validate(data)
    except ValidationError as exc:
        fields = ", ".join(
            ".".join(str(part) for part in err["loc"]) or "root" for err in exc.errors()
        )
        raise ConfigError(f"Invalid configuration in '{target}' (check: {fields}).") from exc


def save_config(config: AppConfig, path: Path | None = None) -> Path:
    """Persist AppConfig to TOML using JSON-escaped strings and an explicit no-secrets header."""
    if config.model is None:
        raise ConfigError(
            "Cannot save config without a model. "
            "Set one with: sensei config --model <provider/model>"
        )
    target = path if path is not None else config_path()
    content = (
        "# shell-sensei config. API keys belong in environment variables, never here.\n"
        f"model = {json.dumps(config.model)}\n"
    )
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
    except OSError as exc:
        reason = exc.strerror or type(exc).__name__
        raise ConfigError(f"Could not write config file '{target}': {reason}.") from exc
    return target


def ensure_config(path: Path | None = None) -> AppConfig:
    """Load the existing config, or return a model-less config without writing a file.

    Unlike earlier versions this never invents a default provider: persisting a
    model happens only when the user runs ``sensei config``.
    """
    target = path if path is not None else config_path()
    try:
        exists = target.exists()
    except OSError as exc:
        reason = exc.strerror or type(exc).__name__
        raise ConfigError(f"Could not access config file '{target}': {reason}.") from exc

    if not exists:
        return AppConfig()
    return load_config(target)


def _provider_of(model: str) -> str | None:
    """Return the litellm provider prefix of a model string, if it has one."""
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

    Raises ValueError for an explicitly blank flag value. Returns None when no
    source provides a model; callers must not fall back to a hard-coded default.
    """
    if flag_model is not None:
        resolved = flag_model.strip()
        if not resolved:
            raise ValueError("Model name must not be empty")
        return ResolvedModel(model=resolved, source="flag", provider=_provider_of(resolved))

    if config is not None and config.model:
        return ResolvedModel(
            model=config.model, source="config", provider=_provider_of(config.model)
        )

    detected = detect_provider_from_env(environ)
    if detected is not None:
        provider, env_var = detected
        return ResolvedModel(
            model=SUGGESTED_MODELS[provider],
            source="env",
            provider=provider,
            env_var=env_var,
        )
    return None
