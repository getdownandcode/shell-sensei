"""Tests for TOML config loading, saving, and default initialization."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

from shell_sensei.config import ConfigError, config_path, ensure_config, load_config, save_config
from shell_sensei.models import DEFAULT_MODEL, AppConfig

if sys.version_info >= (3, 11):
    import tomllib
else:
    import tomli as tomllib  # type: ignore[import-not-found, unused-ignore]


def test_config_path_ends_with_expected_location() -> None:
    path = config_path()
    assert path.name == "config.toml"
    assert path.parent.name == "shell-sensei"


def test_load_config_missing_file_returns_default(tmp_path: Path) -> None:
    missing = tmp_path / "missing" / "config.toml"
    cfg = load_config(missing)
    assert cfg == AppConfig(model=DEFAULT_MODEL)
    assert cfg.model == "gemini/gemini-3.5-flash-lite"


def test_save_and_load_roundtrip_custom_model(tmp_path: Path) -> None:
    target = tmp_path / "nested" / "config.toml"
    saved_path = save_config(AppConfig(model="openai/gpt-4o-mini"), target)

    assert saved_path == target
    assert target.exists()

    raw_text = target.read_text(encoding="utf-8")
    assert "API_KEY" not in raw_text
    assert "sk-" not in raw_text
    parsed = tomllib.loads(raw_text)
    assert set(parsed.keys()) == {"model"}

    loaded = load_config(target)
    assert loaded.model == "openai/gpt-4o-mini"


def test_save_config_escapes_special_characters_via_json(tmp_path: Path) -> None:
    target = tmp_path / "config.toml"
    weird_model = 'custom/model-"quoted"\\v1'
    save_config(AppConfig(model=weird_model), target)
    loaded = load_config(target)
    assert loaded.model == weird_model


def test_load_config_malformed_toml_raises_config_error_without_leaking_contents(
    tmp_path: Path,
) -> None:
    target = tmp_path / "config.toml"
    secret = "sk-super-secret-value-12345"
    target.write_text(f"model = {secret} [broken\n", encoding="utf-8")

    with pytest.raises(ConfigError) as exc_info:
        load_config(target)

    msg = str(exc_info.value)
    assert str(target) in msg
    assert secret not in msg


@pytest.mark.parametrize("bad_model", ["", "   "])
def test_load_config_empty_model_raises_config_error(tmp_path: Path, bad_model: str) -> None:
    target = tmp_path / "config.toml"
    target.write_text(f'model = "{bad_model}"\n', encoding="utf-8")

    with pytest.raises(ConfigError) as exc_info:
        load_config(target)

    assert str(target) in str(exc_info.value)


def test_load_config_invalid_schema_does_not_leak_secret_field(tmp_path: Path) -> None:
    target = tmp_path / "config.toml"
    secret = "sk-secret-token-999"
    target.write_text(f'model = 12345\napi_key = "{secret}"\n', encoding="utf-8")

    with pytest.raises(ConfigError) as exc_info:
        load_config(target)

    msg = str(exc_info.value)
    assert str(target) in msg
    assert secret not in msg


def test_load_config_os_error_raises_config_error(tmp_path: Path) -> None:
    directory_path = tmp_path / "as_dir"
    directory_path.mkdir()

    with pytest.raises(ConfigError) as exc_info:
        load_config(directory_path)

    assert str(directory_path) in str(exc_info.value)


def test_ensure_config_creates_default_then_preserves_existing(tmp_path: Path) -> None:
    target = tmp_path / "shell-sensei" / "config.toml"
    assert not target.exists()

    created = ensure_config(target)
    assert created.model == DEFAULT_MODEL
    assert target.exists()

    save_config(AppConfig(model="anthropic/claude-3-5-sonnet"), target)
    reloaded = ensure_config(target)
    assert reloaded.model == "anthropic/claude-3-5-sonnet"
