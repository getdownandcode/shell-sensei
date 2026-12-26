"""Tests for TOML config loading, saving, and default initialization."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from shell_sensei.config import (
    SUGGESTED_MODELS,
    ConfigError,
    config_path,
    detect_provider_from_env,
    load_config,
    provider_of,
    resolve_model,
    save_config,
)
from shell_sensei.models import AppConfig, validate_model_name

if sys.version_info >= (3, 11):
    import tomllib
else:
    import tomli as tomllib  # type: ignore[import-not-found, unused-ignore]


def test_config_path_ends_with_expected_location() -> None:
    path = config_path()
    assert path.name == "config.toml"
    assert path.parent.name == "shell-sensei"


def test_load_config_missing_file_returns_no_model(tmp_path: Path) -> None:
    missing = tmp_path / "missing" / "config.toml"
    cfg = load_config(missing)
    assert cfg == AppConfig(model=None)
    assert cfg.model is None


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


def test_load_config_missing_returns_no_model_without_writing(tmp_path: Path) -> None:
    target = tmp_path / "shell-sensei" / "config.toml"
    assert not target.exists()

    loaded = load_config(target)
    assert loaded.model is None
    assert not target.exists()

    save_config(AppConfig(model="anthropic/claude-haiku-4-5"), target)
    reloaded = load_config(target)
    assert reloaded.model == "anthropic/claude-haiku-4-5"


@pytest.mark.parametrize(
    ("model", "expected"),
    [
        ("openai/gpt-4o-mini", "openai"),
        ("OpenAI/gpt-4o", "openai"),
        ("openrouter/openai/gpt-4o", "openrouter"),
        ("gemini/gemini-2.5-flash", "gemini"),
        ("gpt-4o-mini", None),
        ("/leading-slash", None),
        ("   /blank-prefix", None),
    ],
)
def test_provider_of(model: str, expected: str | None) -> None:
    assert provider_of(model) == expected


def test_save_config_without_model_raises(tmp_path: Path) -> None:
    with pytest.raises(ConfigError):
        save_config(AppConfig(model=None), tmp_path / "config.toml")


@pytest.mark.parametrize(
    ("flag", "saved", "environ", "expected_model", "expected_source"),
    [
        (
            "openai/gpt-4o-mini",
            "gemini/gemini-2.5-flash",
            {"ANTHROPIC_API_KEY": "x"},
            "openai/gpt-4o-mini",
            "flag",
        ),
        (
            None,
            "anthropic/claude-haiku-4-5",
            {"OPENAI_API_KEY": "x"},
            "anthropic/claude-haiku-4-5",
            "config",
        ),
        (
            None,
            None,
            {"OPENAI_API_KEY": "x", "GEMINI_API_KEY": "y"},
            SUGGESTED_MODELS["gemini"],
            "env",
        ),
        (None, None, {"OPENAI_API_KEY": "x"}, SUGGESTED_MODELS["openai"], "env"),
        (None, None, {"ANTHROPIC_API_KEY": "x"}, SUGGESTED_MODELS["anthropic"], "env"),
        (None, None, {"GROQ_API_KEY": "x"}, SUGGESTED_MODELS["groq"], "env"),
        (None, None, {"GOOGLE_API_KEY": "x"}, SUGGESTED_MODELS["gemini"], "env"),
        (
            None,
            None,
            {"OPENAI_API_KEY": "   ", "ANTHROPIC_API_KEY": "z"},
            SUGGESTED_MODELS["anthropic"],
            "env",
        ),
    ],
)
def test_resolve_model_order(
    flag: str | None,
    saved: str | None,
    environ: dict[str, str],
    expected_model: str,
    expected_source: str,
) -> None:
    resolved = resolve_model(flag, AppConfig(model=saved), environ=environ)
    assert resolved is not None
    assert resolved.model == expected_model
    assert resolved.source == expected_source


def test_resolve_model_none_without_any_source() -> None:
    assert resolve_model(None, AppConfig(model=None), environ={}) is None
    assert detect_provider_from_env({}) is None


def test_resolve_model_blank_flag_raises() -> None:
    with pytest.raises(ValueError):
        resolve_model("   ", AppConfig(model="openai/gpt-4o-mini"), environ={})


def test_detect_provider_from_env_first_found_wins() -> None:
    assert detect_provider_from_env({"GROQ_API_KEY": "g", "OPENAI_API_KEY": "o"}) == (
        "openai",
        "OPENAI_API_KEY",
    )


def test_config_roundtrips_non_bmp_model_name(tmp_path: Path) -> None:
    path = tmp_path / "config.toml"
    cfg = AppConfig(model="custom/🌧")
    save_config(cfg, path)
    assert load_config(path) == cfg


def test_failed_config_publication_preserves_previous_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "config.toml"
    original = AppConfig(model="test/original")
    save_config(original, path)

    def fail_replace(src: Path, dst: Path) -> None:
        raise PermissionError("test file is busy")

    monkeypatch.setattr("shell_sensei.config.os.replace", fail_replace)
    with pytest.raises(ConfigError, match="Could not write"):
        save_config(AppConfig(model="test/replacement"), path)
    assert load_config(path) == original
    assert list(tmp_path.iterdir()) == [path]


@pytest.mark.parametrize(
    "bad_model",
    [
        "sk-demo-fixture-key-55555",
        "provider/sk-or-v1-test-fixture-value",
        "AIzaexampleplaceholder000000000000000",
        "gsk_demo_synthetic_only_fixture",
        "nvapi-synthetic-test-fixture-00000",
        "https://demo-user:example-pass@host.example/repo",
        "https://example-token@host.example/model",
        "provider/model?api_key=demo-value",
        "Bearer example-test-value",
        "provider/model\x7f",
        "\tprovider/model",
        "provider/foo\nbar",
        "provider/\x1b[31mmodel",
    ],
)
def test_secret_and_control_models_rejected_at_config_boundaries(
    tmp_path: Path, bad_model: str
) -> None:
    target = tmp_path / "config.toml"
    original = b'model = "test/original"\n'
    target.write_bytes(original)
    with pytest.raises(ValueError) as invalid:
        AppConfig(model=bad_model)
    assert bad_model not in str(invalid.value)
    with pytest.raises(ValueError) as flag_error:
        resolve_model(bad_model, environ={})
    assert bad_model not in str(flag_error.value)
    with pytest.raises(ConfigError) as save_error:
        save_config(AppConfig.model_construct(model=bad_model), target)
    assert bad_model not in str(save_error.value)
    assert target.read_bytes() == original
    target.write_text("model = " + json.dumps(bad_model) + "\n", encoding="utf-8")
    with pytest.raises(ConfigError) as load_error:
        load_config(target)
    assert bad_model not in str(load_error.value)


def test_exported_key_cannot_be_used_as_model_even_without_recognizable_shape(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    secret = "fixtureOpaque123"
    env = {"OPENROUTER_API_KEY": secret}
    monkeypatch.setenv("OPENROUTER_API_KEY", secret)
    target = tmp_path / "config.toml"
    for model in (secret, "custom/" + secret):
        with pytest.raises(ValueError, match="Invalid model name") as resolved_error:
            resolve_model(model, environ=env)
        assert secret not in str(resolved_error.value)
        with pytest.raises(ConfigError, match="Invalid model name") as saved_error:
            save_config(AppConfig.model_construct(model=model), target)
        assert secret not in str(saved_error.value)
        assert not target.exists()
    target.write_text("model = " + json.dumps(secret), encoding="utf-8")
    with pytest.raises(ConfigError) as load_error:
        load_config(target)
    assert secret not in str(load_error.value)


@pytest.mark.parametrize(
    "model",
    [
        "gpt-4o-mini",
        "openrouter/openai/gpt-oss-120b:free",
        "custom/org-name/Model9StandalonePinnedSnapshot20261226a4e5f67890abcdef0123456789",
        "ollama/llama3.2:3b",
        "anthropic/claude-haiku-4-5",
        "custom/🌧",
    ],
)
def test_legitimate_model_names_remain_valid(model: str) -> None:
    assert validate_model_name(" " + model + " ", environ={"OPENAI_API_KEY": "x"}) == model
    assert AppConfig(model=model).model == model
    resolved = resolve_model(model, environ={})
    assert resolved is not None
    assert resolved.model == model
