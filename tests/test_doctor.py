"""Tests for shell-sensei diagnostic checks and report formatting."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import Mock

import pytest

from shell_sensei.config import save_config
from shell_sensei.doctor import (
    API_KEY_ENVS,
    CheckResult,
    DoctorReport,
    api_key_envs_for_model,
    format_report,
    key_setup_hint,
    run_doctor,
)
from shell_sensei.llm import LLMError
from shell_sensei.models import AppConfig, Context


def _clear_all_api_keys(monkeypatch: pytest.MonkeyPatch) -> None:
    for env_names in API_KEY_ENVS.values():
        for name in env_names:
            monkeypatch.delenv(name, raising=False)


def _mock_context(monkeypatch: pytest.MonkeyPatch, tools: list[str] | None = None) -> None:
    ctx = Context(
        os="macOS",
        shell="zsh",
        cwd="/Users/dev/project",
        tools=tools if tools is not None else ["git", "uv"],
    )
    monkeypatch.setattr("shell_sensei.doctor.detect_context", lambda: ctx)


@pytest.mark.parametrize(
    ("model", "expected"),
    [
        ("gemini/gemini-3.5-flash-lite", ("GEMINI_API_KEY", "GOOGLE_API_KEY")),
        ("google/gemini-2.5-flash", ("GEMINI_API_KEY", "GOOGLE_API_KEY")),
        ("openai/gpt-4o-mini", ("OPENAI_API_KEY",)),
        ("OpenAI/gpt-4o", ("OPENAI_API_KEY",)),
        ("anthropic/claude-3-5-sonnet", ("ANTHROPIC_API_KEY",)),
        ("groq/llama-3.3-70b", ("GROQ_API_KEY",)),
        ("openrouter/openai/gpt-4o", ("OPENROUTER_API_KEY",)),
        ("deepseek/deepseek-chat", ("DEEPSEEK_API_KEY",)),
        ("mistral/mistral-large", ("MISTRAL_API_KEY",)),
        ("cohere/command-r", ("COHERE_API_KEY",)),
        ("xai/grok-2", ("XAI_API_KEY",)),
        ("unknown/some-model", ()),
        ("gpt-4o-mini", ()),
    ],
)
def test_api_key_envs_for_model(model: str, expected: tuple[str, ...]) -> None:
    assert api_key_envs_for_model(model) == expected


def test_run_doctor_all_ok_hides_secret_value(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _clear_all_api_keys(monkeypatch)
    _mock_context(monkeypatch)
    secret = "sk-test-secret-value-987654"
    monkeypatch.setenv("OPENAI_API_KEY", secret)

    cfg_path = tmp_path / "config.toml"
    save_config(AppConfig(model="openai/gpt-4o-mini"), cfg_path)

    pinged: list[str] = []
    report = run_doctor(cfg_path, ping=lambda model: pinged.append(model))

    assert report.ok is True
    assert report.config == AppConfig(model="openai/gpt-4o-mini")
    assert report.config_path == cfg_path
    assert pinged == ["openai/gpt-4o-mini"]
    assert [c.name for c in report.checks] == ["config", "api_key", "model", "environment"]
    assert all(c.status == "ok" for c in report.checks)

    api_check = report.checks[1]
    assert "OPENAI_API_KEY" in api_check.detail
    assert secret not in api_check.detail

    env_check = report.checks[3]
    assert env_check.detail == "macOS · zsh · cwd=/Users/dev/project · tools: git, uv"

    formatted = format_report(report)
    assert secret not in formatted
    assert formatted.endswith("doctor: ok")


def test_run_doctor_missing_key_errors_and_skips_ping(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _clear_all_api_keys(monkeypatch)
    _mock_context(monkeypatch, tools=[])

    cfg_path = tmp_path / "config.toml"
    save_config(AppConfig(model="gemini/gemini-3.5-flash-lite"), cfg_path)

    ping = Mock()

    report = run_doctor(cfg_path, ping=ping)

    assert report.ok is False
    ping.assert_not_called()
    assert report.checks[0].status == "ok"
    assert report.checks[1].status == "error"
    assert "GEMINI_API_KEY" in report.checks[1].detail
    assert report.checks[2].status == "warn"
    assert report.checks[2].detail.startswith("skipped:")
    assert report.checks[3].detail.endswith("tools: none detected")


def test_run_doctor_unknown_provider_warns_and_skips_ping(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _clear_all_api_keys(monkeypatch)
    _mock_context(monkeypatch)

    cfg_path = tmp_path / "config.toml"
    save_config(AppConfig(model="ollama/llama3"), cfg_path)

    ping = Mock()

    report = run_doctor(cfg_path, ping=ping)

    ping.assert_not_called()
    assert report.ok is True
    assert report.checks[1].status == "warn"
    assert "Unknown provider" in report.checks[1].detail
    assert "doctor: ok" not in format_report(report)
    assert "warning(s)" in format_report(report)
    assert report.checks[2].status == "warn"
    assert report.checks[2].detail.startswith("skipped:")


@pytest.mark.parametrize("secret", ["gsk_secret_token_do_not_expose", "X@987"])
def test_run_doctor_ping_llm_error_marks_model_error_without_key_leak(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, secret: str
) -> None:
    _clear_all_api_keys(monkeypatch)
    _mock_context(monkeypatch)
    monkeypatch.setenv("GROQ_API_KEY", secret)

    cfg_path = tmp_path / "config.toml"
    save_config(AppConfig(model="groq/llama-3.3-70b"), cfg_path)

    def failing_ping(model: str) -> None:
        raise LLMError(f"Unauthorized with key {secret}")

    report = run_doctor(cfg_path, ping=failing_ping)

    assert report.ok is False
    model_check = report.checks[2]
    assert model_check.name == "model"
    assert model_check.status == "error"
    assert secret not in model_check.detail


def test_run_doctor_ping_unexpected_exception_uses_generic_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _clear_all_api_keys(monkeypatch)
    _mock_context(monkeypatch)
    secret = "sk-ant-secret-xyz"
    monkeypatch.setenv("ANTHROPIC_API_KEY", secret)

    cfg_path = tmp_path / "config.toml"
    save_config(AppConfig(model="anthropic/claude-3-5-sonnet"), cfg_path)

    def crashing_ping(model: str) -> None:
        raise RuntimeError(f"boom {secret}")

    report = run_doctor(cfg_path, ping=crashing_ping)

    assert report.ok is False
    model_check = report.checks[2]
    assert model_check.status == "error"
    assert secret not in model_check.detail


def test_run_doctor_bad_config_marks_config_error_and_skips_downstream(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _clear_all_api_keys(monkeypatch)
    _mock_context(monkeypatch)

    bad_cfg = tmp_path / "config.toml"
    bad_cfg.write_text("model = [broken\n", encoding="utf-8")

    ping = Mock()

    report = run_doctor(bad_cfg, ping=ping)

    ping.assert_not_called()
    assert report.config is None
    assert report.ok is False
    assert report.checks[0].status == "error"
    assert report.checks[1].status == "warn"
    assert report.checks[1].detail.startswith("skipped:")
    assert report.checks[2].status == "warn"
    assert report.checks[2].detail.startswith("skipped:")
    assert report.checks[3].status == "ok"


def test_format_report_includes_header_checks_and_summary() -> None:
    report = DoctorReport(
        config=None,
        config_path=Path("/tmp/config.toml"),
        checks=(
            CheckResult(name="config", status="error", detail="bad toml"),
            CheckResult(
                name="api_key",
                status="warn",
                detail="skipped: config could not be loaded",
            ),
            CheckResult(
                name="model",
                status="warn",
                detail="skipped: config could not be loaded",
            ),
            CheckResult(
                name="environment",
                status="ok",
                detail="Linux · bash · cwd=/tmp · tools: git",
            ),
        ),
    )
    text = format_report(report)
    lines = text.splitlines()
    assert lines[0] == "shell-sensei doctor"
    assert "[error] config: bad toml" in lines
    assert "[warn] api_key: skipped: config could not be loaded" in lines
    assert "[warn] model: skipped: config could not be loaded" in lines
    assert "[ok] environment: Linux · bash · cwd=/tmp · tools: git" in lines
    assert lines[-1] == "doctor: found 1 error(s) - fix the errors above"


@pytest.mark.parametrize(
    ("model", "shell", "expected"),
    [
        ("openai/gpt-4o-mini", "zsh", "export OPENAI_API_KEY='YOUR_KEY_HERE'"),
        ("openai/gpt-4o-mini", "bash", "export OPENAI_API_KEY='YOUR_KEY_HERE'"),
        ("openai/gpt-4o-mini", "sh", "export OPENAI_API_KEY='YOUR_KEY_HERE'"),
        (
            "gemini/gemini-3.5-flash-lite",
            "zsh",
            "export GEMINI_API_KEY='YOUR_KEY_HERE'",
        ),
        (
            "gemini/gemini-3.5-flash-lite",
            "fish",
            "set -x GEMINI_API_KEY 'YOUR_KEY_HERE'",
        ),
        (
            "anthropic/claude-3-5-sonnet",
            "powershell",
            '$env:ANTHROPIC_API_KEY="YOUR_KEY_HERE"',
        ),
        (
            "groq/llama-3.3-70b",
            "PowerShell",
            '$env:GROQ_API_KEY="YOUR_KEY_HERE"',
        ),
        ("openai/gpt-4o-mini", "cmd", "set OPENAI_API_KEY=YOUR_KEY_HERE"),
        ("openai/gpt-4o-mini", "nushell", "export OPENAI_API_KEY='YOUR_KEY_HERE'"),
    ],
)
def test_key_setup_hint_known_providers_by_shell(model: str, shell: str, expected: str) -> None:
    hint = key_setup_hint(model, shell)
    assert hint == expected
    assert "\n" not in hint
    assert "YOUR_KEY_HERE" in hint


@pytest.mark.parametrize(
    ("model", "shell", "expected_provider"),
    [
        ("ollama/llama3", "zsh", "ollama"),
        ("ollama/llama3", "powershell", "ollama"),
        ("gpt-4o-mini", "bash", "gpt-4o-mini"),
    ],
)
def test_key_setup_hint_unknown_or_bare_model_never_invents_env_var(
    model: str,
    shell: str,
    expected_provider: str,
) -> None:
    hint = key_setup_hint(model, shell)
    assert "\n" not in hint
    assert "_API_KEY" not in hint
    assert expected_provider in hint
    assert "environment variable" in hint.lower()
    assert "config" in hint.lower()
    assert "sensei doctor" in hint


def test_run_doctor_autodetects_provider_from_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _clear_all_api_keys(monkeypatch)
    _mock_context(monkeypatch)
    monkeypatch.setenv("GROQ_API_KEY", "gsk-test-secret")

    cfg_path = tmp_path / "config.toml"  # intentionally not saved: no saved model
    pinged: list[str] = []
    report = run_doctor(cfg_path, ping=lambda model: pinged.append(model))

    assert report.model == "groq/openai/gpt-oss-120b"
    assert report.model_source == "env"
    assert pinged == ["groq/openai/gpt-oss-120b"]
    assert report.ok is True
    api_check = report.checks[1]
    assert "auto-detected" in api_check.detail
    assert "GROQ_API_KEY is set" in api_check.detail
    assert "gsk-test-secret" not in api_check.detail


def test_run_doctor_no_saved_model_and_no_env_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _clear_all_api_keys(monkeypatch)
    _mock_context(monkeypatch)

    ping = Mock()

    report = run_doctor(tmp_path / "config.toml", ping=ping)

    assert report.model is None
    assert report.model_source is None
    ping.assert_not_called()
    assert report.ok is False
    assert report.checks[1].status == "error"
    assert "GEMINI_API_KEY" in report.checks[1].detail
    assert "sensei config" in report.checks[1].detail
    assert report.checks[2].status == "warn"


def test_unavailable_work_directory_is_reported_without_traceback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _clear_all_api_keys(monkeypatch)

    def missing_cwd() -> Context:
        raise FileNotFoundError("working directory no longer exists")

    monkeypatch.setattr("shell_sensei.doctor.detect_context", missing_cwd)
    report = run_doctor(tmp_path / "config.toml")
    assert report.checks[-1].status == "error"
    assert "accessible directory" in report.checks[-1].detail


def test_doctor_does_not_show_or_ping_model_containing_credentials(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _clear_all_api_keys(monkeypatch)
    _mock_context(monkeypatch)
    secret = "SYNTHETIC_MODEL_INPUT_ONLY_4678"
    monkeypatch.setenv("OPENROUTER_API_KEY", secret)
    target = tmp_path / "config.toml"
    target.write_text(f'model = "{secret}"\n', encoding="utf-8")
    ping = Mock()
    report = run_doctor(target, ping=ping)
    assert report.ok is False
    assert report.checks[0].status == "error"
    assert secret not in format_report(report)
    ping.assert_not_called()
