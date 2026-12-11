"""TOML configuration persistence via platformdirs without storing secrets."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import platformdirs
from pydantic import ValidationError

from shell_sensei.models import AppConfig

if sys.version_info >= (3, 11):
    import tomllib
else:
    import tomli as tomllib  # type: ignore[import-not-found, unused-ignore]


class ConfigError(ValueError):
    """Raised when configuration cannot be read, parsed, written, or validated."""


def config_path() -> Path:
    """Return the OS-appropriate path to shell-sensei's config.toml."""
    return Path(platformdirs.user_config_dir("shell-sensei", appauthor=False)) / "config.toml"


def load_config(path: Path | None = None) -> AppConfig:
    """Load and validate AppConfig from TOML, returning defaults if the file is absent."""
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
            f"Invalid TOML syntax in config file '{target}'. Fix or delete it to use defaults."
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
    """Create a default config file if missing, otherwise load the existing config."""
    target = path if path is not None else config_path()
    try:
        exists = target.exists()
    except OSError as exc:
        reason = exc.strerror or type(exc).__name__
        raise ConfigError(f"Could not access config file '{target}': {reason}.") from exc

    if not exists:
        default = AppConfig()
        save_config(default, target)
        return default
    return load_config(target)
