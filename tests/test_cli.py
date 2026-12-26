"""Tests for the CLI entry point and workflow orchestration."""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

import pytest
from typer.testing import CliRunner

from shell_sensei import __version__, cli
from shell_sensei.config import ConfigError
from shell_sensei.doctor import API_KEY_ENVS, CheckResult, DoctorReport
from shell_sensei.llm import LLMError
from shell_sensei.models import AppConfig, CommandSuggestion, Context, ExecutionResult
from shell_sensei.recipes import load_recipes

runner = CliRunner()


@pytest.fixture(autouse=True)
def _clear_api_key_envs(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Keep all CLI tests isolated from real env API keys and real user config files."""
    for env_names in API_KEY_ENVS.values():
        for env_name in env_names:
            monkeypatch.delenv(env_name, raising=False)
    monkeypatch.setattr(cli, "config_path", lambda: tmp_path / "isolated-config.toml")
    # Existing entry-point scenarios use simple text summaries; only staged
    # follow-up cases opt into a structured next action.
    monkeypatch.setattr(
        cli,
        "summarize_interactive_output",
        lambda prompt, result, model: (
            cli.summarize_output(prompt, result, model),  # type: ignore[attr-defined]  # patched below
            None,
        ),
    )


def _sample_ctx(shell: str = "zsh") -> Context:
    return Context(os="macOS", shell=shell, cwd="/Users/dev/project", tools=["git", "ls"])


def _patch_basic_env(
    monkeypatch: pytest.MonkeyPatch,
    *,
    model: str | None = "gemini/gemini-3.5-flash-lite",
    shell: str = "zsh",
) -> None:
    monkeypatch.setattr(cli, "load_config", lambda *a, **kw: AppConfig(model=model))
    monkeypatch.setattr(cli, "detect_context", lambda: _sample_ctx(shell=shell))


def test_version_flag() -> None:
    result = runner.invoke(cli.app, ["--version"])
    assert result.exit_code == 0
    assert f"shell-sensei {__version__}" in result.stdout


def test_help_flag() -> None:
    result = runner.invoke(cli.app, ["--help"])
    assert result.exit_code == 0
    ansi_re = r"\x1b(?:\[[0-9;?]*[ -/]*[@-~]|\][^\x07\x1b]*(?:\x07|\x1b\\))"
    normalized = re.sub(r"\s+", "", re.sub(ansi_re, "", result.stdout))
    assert "shell-sensei" in normalized
    assert "--interactive" in normalized


def test_no_args_shows_help() -> None:
    result = runner.invoke(cli.app, [])
    assert result.exit_code == 0
    assert "Usage:" in result.stdout
    assert "doctor" in result.stdout
    assert "config" in result.stdout


def test_flags_without_prompt_exits_one() -> None:
    result = runner.invoke(cli.app, ["--dry-run"])
    assert result.exit_code == 1
    assert "prompt" in result.output.lower()


def test_safe_flow_runs_and_summarizes(monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_basic_env(monkeypatch, model="openai/gpt-4o-mini")
    propose_calls: list[tuple[str, Context, str]] = []
    run_calls: list[tuple[str, str, str | None, bool]] = []
    summarize_calls: list[tuple[str, ExecutionResult, str]] = []

    def fake_propose(prompt: str, ctx: Context, model: str) -> CommandSuggestion:
        propose_calls.append((prompt, ctx, model))
        return CommandSuggestion(
            command="ls",
            explanation="List directory contents.",
            reads_only=True,
            flag_breakdown=None,
        )

    def fake_run(
        command: str,
        shell: str = "bash",
        cwd: str | None = None,
        stream: bool = True,
    ) -> ExecutionResult:
        run_calls.append((command, shell, cwd, stream))
        return ExecutionResult(
            returncode=0,
            stdout="a.txt\n",
            stderr="",
            combined_output="a.txt\n",
        )

    def fake_summarize(prompt: str, result: ExecutionResult, model: str) -> str:
        summarize_calls.append((prompt, result, model))
        return "summary text"

    monkeypatch.setattr(cli, "propose_command", fake_propose)
    monkeypatch.setattr(cli, "run_command", fake_run)
    monkeypatch.setattr(cli, "summarize_output", fake_summarize)

    result = runner.invoke(cli.app, ["list", "files"])
    assert result.exit_code == 0
    assert propose_calls[0][0] == "list files"
    assert propose_calls[0][2] == "openai/gpt-4o-mini"
    assert len(run_calls) == 1
    assert run_calls[0] == ("ls", "zsh", "/Users/dev/project", True)
    assert len(summarize_calls) == 1
    assert summarize_calls[0][2] == "openai/gpt-4o-mini"
    assert "summary text" in result.output
    assert "safe" in result.output


def test_model_override_passed_to_propose_and_summarize(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_basic_env(monkeypatch, model="gemini/gemini-3.5-flash-lite")
    seen_models: list[str] = []

    def fake_propose(prompt: str, ctx: Context, model: str) -> CommandSuggestion:
        seen_models.append(model)
        return CommandSuggestion(
            command="pwd",
            explanation="Print working directory.",
            reads_only=True,
        )

    monkeypatch.setattr(cli, "propose_command", fake_propose)
    monkeypatch.setattr(
        cli,
        "run_command",
        lambda *a, **kw: ExecutionResult(
            returncode=0,
            stdout="/tmp\n",
            stderr="",
            combined_output="/tmp\n",
        ),
    )

    def fake_summarize(prompt: str, res: ExecutionResult, model: str) -> str:
        seen_models.append(model)
        return "In /tmp."

    monkeypatch.setattr(cli, "summarize_output", fake_summarize)

    result = runner.invoke(cli.app, ["--model", "anthropic/claude-3-5-sonnet", "where", "am", "i"])
    assert result.exit_code == 0
    assert seen_models == ["anthropic/claude-3-5-sonnet", "anthropic/claude-3-5-sonnet"]


def test_no_model_and_no_env_key_exits_one_with_guidance(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_basic_env(monkeypatch, model=None)
    monkeypatch.setattr(
        cli,
        "propose_command",
        lambda *a, **kw: pytest.fail("propose must not run without a resolved model"),
    )

    result = runner.invoke(cli.app, ["list", "files"])
    assert result.exit_code == 1
    assert "GEMINI_API_KEY" in result.output
    assert "OPENAI_API_KEY" in result.output
    assert "sensei config" in result.output


def test_env_autodetect_uses_suggested_model(monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_basic_env(monkeypatch, model=None)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-not-real")
    seen_models: list[str] = []

    def fake_propose(prompt: str, ctx: Context, model: str) -> CommandSuggestion:
        seen_models.append(model)
        return CommandSuggestion(command="pwd", explanation="Print cwd.", reads_only=True)

    monkeypatch.setattr(cli, "propose_command", fake_propose)
    monkeypatch.setattr(
        cli,
        "run_command",
        lambda *a, **kw: ExecutionResult(
            returncode=0, stdout="/tmp\n", stderr="", combined_output="/tmp\n"
        ),
    )
    monkeypatch.setattr(cli, "summarize_output", lambda *a, **kw: "In /tmp.")

    result = runner.invoke(cli.app, ["where", "am", "i"])
    assert result.exit_code == 0
    assert seen_models == ["openai/gpt-4o-mini"]


def test_saved_config_wins_over_env_autodetect(monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_basic_env(monkeypatch, model="anthropic/claude-haiku-4-5")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-not-real")
    seen_models: list[str] = []

    def fake_propose(prompt: str, ctx: Context, model: str) -> CommandSuggestion:
        seen_models.append(model)
        return CommandSuggestion(command="pwd", explanation="Print cwd.", reads_only=True)

    monkeypatch.setattr(cli, "propose_command", fake_propose)
    monkeypatch.setattr(
        cli,
        "run_command",
        lambda *a, **kw: ExecutionResult(
            returncode=0, stdout="/tmp\n", stderr="", combined_output="/tmp\n"
        ),
    )
    monkeypatch.setattr(cli, "summarize_output", lambda *a, **kw: "In /tmp.")

    result = runner.invoke(cli.app, ["where", "am", "i"])
    assert result.exit_code == 0
    assert seen_models == ["anthropic/claude-haiku-4-5"]


def test_config_error_exits_one(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail_config(*a: object, **kw: object) -> AppConfig:
        raise ConfigError("Broken TOML")

    monkeypatch.setattr(cli, "load_config", fail_config)
    monkeypatch.setattr(
        cli,
        "propose_command",
        lambda *a, **kw: pytest.fail("propose_command should not run on config error"),
    )

    result = runner.invoke(cli.app, ["list", "files"])
    assert result.exit_code == 1
    assert "Broken TOML" in result.output


def test_clarification_returns_zero_without_running(monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_basic_env(monkeypatch)
    monkeypatch.setattr(
        cli,
        "propose_command",
        lambda prompt, ctx, model: CommandSuggestion(
            command=None,
            explanation="Ambiguous request.",
            reads_only=True,
            clarification="Which directory should I search?",
        ),
    )
    monkeypatch.setattr(
        cli,
        "run_command",
        lambda *a, **kw: pytest.fail("run_command must not be called for clarification"),
    )

    result = runner.invoke(cli.app, ["find", "it"])
    assert result.exit_code == 0
    assert "Which directory should I search?" in result.output


def test_blocked_command_refused_even_with_yes_and_dry_run(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_basic_env(monkeypatch)
    monkeypatch.setattr(
        cli,
        "propose_command",
        lambda prompt, ctx, model: CommandSuggestion(
            command="rm -rf /",
            explanation="Delete everything.",
            reads_only=False,
        ),
    )
    monkeypatch.setattr(
        cli,
        "run_command",
        lambda *a, **kw: pytest.fail("blocked command must never execute"),
    )

    for flags in (["--yes"], ["--dry-run"], ["--yes", "--dry-run"]):
        result = runner.invoke(cli.app, [*flags, "wipe", "disk"])
        assert result.exit_code == 2
        assert "blocked" in result.output.lower()


def test_caution_decline_and_accept_and_yes_override(monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_basic_env(monkeypatch)
    monkeypatch.setattr(
        cli,
        "propose_command",
        lambda prompt, ctx, model: CommandSuggestion(
            command="rm old.log",
            explanation="Remove old.log.",
            reads_only=False,
        ),
    )
    run_calls: list[str] = []

    def fake_run(command: str, **kwargs: object) -> ExecutionResult:
        run_calls.append(command)
        return ExecutionResult(returncode=0, stdout="", stderr="", combined_output="")

    monkeypatch.setattr(cli, "run_command", fake_run)
    monkeypatch.setattr(cli, "summarize_output", lambda *a, **kw: "Removed old.log.")

    monkeypatch.setattr(cli, "confirm_execution", lambda cmd: False)
    declined = runner.invoke(cli.app, ["delete", "old", "log"])
    assert declined.exit_code == 3
    assert run_calls == []

    monkeypatch.setattr(cli, "confirm_execution", lambda cmd: True)
    accepted = runner.invoke(cli.app, ["delete", "old", "log"])
    assert accepted.exit_code == 0
    assert run_calls == ["rm old.log"]

    monkeypatch.setattr(
        cli,
        "confirm_execution",
        lambda cmd: pytest.fail("confirm_execution must not be called with --yes"),
    )
    forced = runner.invoke(cli.app, ["--yes", "delete", "old", "log"])
    assert forced.exit_code == 0
    assert run_calls == ["rm old.log", "rm old.log"]


def test_reads_only_false_escalates_safe_command_to_caution(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_basic_env(monkeypatch)
    monkeypatch.setattr(
        cli,
        "propose_command",
        lambda prompt, ctx, model: CommandSuggestion(
            command="ls",
            explanation="Side effect reported by model.",
            reads_only=False,
        ),
    )
    confirm_seen: list[str] = []

    def decline(cmd: str) -> bool:
        confirm_seen.append(cmd)
        return False

    monkeypatch.setattr(cli, "confirm_execution", decline)
    monkeypatch.setattr(
        cli,
        "run_command",
        lambda *a, **kw: pytest.fail("escalated command declined must not execute"),
    )

    result = runner.invoke(cli.app, ["list", "files"])
    assert result.exit_code == 3
    assert confirm_seen == ["ls"]
    assert "caution" in result.output.lower()
    assert "reads_only=False" in result.output


@pytest.mark.parametrize(
    ("command", "reads_only"),
    [
        ("ls", True),
        ("rm old.log", False),
    ],
)
def test_dry_run_skips_confirm_and_execution_for_safe_and_caution(
    monkeypatch: pytest.MonkeyPatch,
    command: str,
    reads_only: bool,
) -> None:
    _patch_basic_env(monkeypatch)
    monkeypatch.setattr(
        cli,
        "propose_command",
        lambda prompt, ctx, model: CommandSuggestion(
            command=command,
            explanation="Dry run test.",
            reads_only=reads_only,
        ),
    )
    monkeypatch.setattr(
        cli,
        "confirm_execution",
        lambda cmd: pytest.fail("confirm_execution must not run on --dry-run"),
    )
    monkeypatch.setattr(
        cli,
        "run_command",
        lambda *a, **kw: pytest.fail("run_command must not run on --dry-run"),
    )

    result = runner.invoke(cli.app, ["--dry-run", "test", "command"])
    assert result.exit_code == 0
    assert "dry-run" in result.output.lower()


def test_raw_flag_skips_summarize_output(monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_basic_env(monkeypatch)
    monkeypatch.setattr(
        cli,
        "propose_command",
        lambda prompt, ctx, model: CommandSuggestion(
            command="ls",
            explanation="List files.",
            reads_only=True,
        ),
    )
    monkeypatch.setattr(
        cli,
        "run_command",
        lambda *a, **kw: ExecutionResult(
            returncode=0,
            stdout="a.txt\n",
            stderr="",
            combined_output="a.txt\n",
        ),
    )

    def fail_summarize(*args: object, **kwargs: object) -> str:
        raise AssertionError("summarize_output must not be called when --raw is passed")

    monkeypatch.setattr(cli, "summarize_output", fail_summarize)

    result = runner.invoke(cli.app, ["--raw", "list", "files"])
    assert result.exit_code == 0


def test_incomplete_capture_reports_skipped_summary(monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_basic_env(monkeypatch)
    monkeypatch.setattr(
        cli,
        "propose_command",
        lambda *a: CommandSuggestion(command="ls", explanation="List files.", reads_only=True),
    )
    monkeypatch.setattr(
        cli,
        "run_command",
        lambda *a, **kw: ExecutionResult(
            returncode=0, stdout="partial output", stderr="", combined_output="", truncated=True
        ),
    )

    def unexpected_call(*args: object, **kwargs: object) -> str:
        pytest.fail("Incomplete output was sent to the model")

    monkeypatch.setattr("shell_sensei.llm._call_model", unexpected_call)
    result = runner.invoke(cli.app, ["list", "files"])

    assert result.exit_code == 0
    assert "Summary skipped because the output capture is incomplete." in result.output


def test_multiline_model_command_rejected_before_gate_and_execution(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_basic_env(monkeypatch)
    bypassing = CommandSuggestion.model_construct(
        command="ls\nrm -rf /",
        explanation="Sneaky two-liner.",
        reads_only=False,
    )
    monkeypatch.setattr(cli, "propose_command", lambda *a, **kw: bypassing)
    monkeypatch.setattr(
        cli,
        "run_command",
        lambda *a, **kw: pytest.fail("multi-line command must never execute"),
    )

    result = runner.invoke(cli.app, ["list", "files"])
    assert result.exit_code == 1
    assert "multi-line" in result.output


@pytest.mark.parametrize(
    ("command", "reads_only"),
    [
        ("cat .env", True),
        ("env", True),
        ("printenv OPENAI_API_KEY", True),
    ],
)
def test_sensitive_commands_force_raw_and_skip_summarize(
    monkeypatch: pytest.MonkeyPatch,
    command: str,
    reads_only: bool,
) -> None:
    _patch_basic_env(monkeypatch)
    monkeypatch.setattr(
        cli,
        "propose_command",
        lambda prompt, ctx, model: CommandSuggestion(
            command=command,
            explanation="Read sensitive data.",
            reads_only=reads_only,
        ),
    )
    monkeypatch.setattr(cli, "confirm_execution", lambda cmd: True)
    monkeypatch.setattr(
        cli,
        "run_command",
        lambda *a, **kw: ExecutionResult(
            returncode=0,
            stdout="SECRET_VALUE_SHOULD_NOT_SUMMARIZE",
            stderr="",
            combined_output="SECRET_VALUE_SHOULD_NOT_SUMMARIZE",
        ),
    )

    def fail_summarize(*args: object, **kwargs: object) -> str:
        raise AssertionError("sensitive command output must never be summarized")

    monkeypatch.setattr(cli, "summarize_output", fail_summarize)

    result = runner.invoke(cli.app, ["show", "secrets"])
    assert result.exit_code == 0
    assert "not be sent to the LLM" in result.output
    assert "SECRET_VALUE_SHOULD_NOT_SUMMARIZE" not in result.output


def test_sensitive_dry_run_notes_raw_and_does_not_execute(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_basic_env(monkeypatch)
    monkeypatch.setattr(
        cli,
        "propose_command",
        lambda prompt, ctx, model: CommandSuggestion(
            command="cat .env",
            explanation="Read env file.",
            reads_only=True,
        ),
    )
    monkeypatch.setattr(
        cli,
        "run_command",
        lambda *a, **kw: pytest.fail("run_command must not run on --dry-run"),
    )

    result = runner.invoke(cli.app, ["--dry-run", "show", "env"])
    assert result.exit_code == 0
    assert "not be sent to the LLM" in result.output


def test_explain_flag_controls_flag_breakdown_output(monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_basic_env(monkeypatch)
    monkeypatch.setattr(
        cli,
        "propose_command",
        lambda prompt, ctx, model: CommandSuggestion(
            command="ls -lh",
            explanation="List files with sizes.",
            reads_only=True,
            flag_breakdown=["-lh: long format with human-readable sizes"],
        ),
    )
    monkeypatch.setattr(
        cli,
        "run_command",
        lambda *a, **kw: ExecutionResult(returncode=0, stdout="", stderr="", combined_output=""),
    )
    monkeypatch.setattr(cli, "summarize_output", lambda *a, **kw: "Done.")

    without_explain = runner.invoke(cli.app, ["list", "files"])
    assert without_explain.exit_code == 0
    assert "-lh: long format with human-readable sizes" not in without_explain.output

    with_explain = runner.invoke(cli.app, ["--explain", "list", "files"])
    assert with_explain.exit_code == 0
    assert "-lh: long format with human-readable sizes" in with_explain.output


def test_propose_llm_error_without_key_shows_export_template(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_basic_env(monkeypatch, model="openai/gpt-4o-mini", shell="zsh")
    monkeypatch.setattr(
        cli,
        "propose_command",
        lambda prompt, ctx, model: (_ for _ in ()).throw(LLMError("Missing or invalid API key.")),
    )

    result = runner.invoke(cli.app, ["list", "files"])
    assert result.exit_code == 1
    assert "Missing or invalid API key." in result.output
    assert "OPENAI_API_KEY" in result.output
    assert "YOUR_KEY_HERE" in result.output


def test_propose_llm_error_with_key_set_never_echoes_secret(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sentinel = "sk-sentinel-secret-do-not-echo-999"
    monkeypatch.setenv("OPENAI_API_KEY", sentinel)
    _patch_basic_env(monkeypatch, model="openai/gpt-4o-mini", shell="zsh")
    monkeypatch.setattr(
        cli,
        "propose_command",
        lambda prompt, ctx, model: (_ for _ in ()).throw(LLMError("Rate limited.")),
    )

    result = runner.invoke(cli.app, ["list", "files"])
    assert result.exit_code == 1
    assert "Rate limited." in result.output
    assert "YOUR_KEY_HERE" not in result.output
    assert sentinel not in result.output


def test_command_failure_returns_exit_four(monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_basic_env(monkeypatch)
    run_calls = 0
    monkeypatch.setattr(
        cli,
        "propose_command",
        lambda prompt, ctx, model: CommandSuggestion(
            command="ls missing",
            explanation="List missing file.",
            reads_only=True,
        ),
    )

    def fake_run(*a: object, **kw: object) -> ExecutionResult:
        nonlocal run_calls
        run_calls += 1
        return ExecutionResult(
            returncode=2,
            stdout="",
            stderr="No such file\n",
            combined_output="No such file\n",
        )

    monkeypatch.setattr(cli, "run_command", fake_run)
    monkeypatch.setattr(cli, "summarize_output", lambda *a, **kw: "File not found.")

    result = runner.invoke(cli.app, ["list", "missing"])
    normalized = re.sub(r"\s+", " ", result.output).lower()
    assert result.exit_code == 4
    assert run_calls == 1
    assert "file not found." in normalized
    assert "exited with status 2" in normalized
    assert "not retried" in normalized
    assert "timed out" not in normalized
    assert "interrupted" not in normalized


def test_command_failure_with_raw_gives_local_guidance_without_model_call(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_basic_env(monkeypatch)
    run_calls = 0
    monkeypatch.setattr(
        cli,
        "propose_command",
        lambda prompt, ctx, model: CommandSuggestion(
            command="ls missing",
            explanation="List missing file.",
            reads_only=True,
        ),
    )

    def fake_run(*a: object, **kw: object) -> ExecutionResult:
        nonlocal run_calls
        run_calls += 1
        return ExecutionResult(
            returncode=1,
            stdout="",
            stderr="No such file\n",
            combined_output="No such file\n",
        )

    monkeypatch.setattr(cli, "run_command", fake_run)
    monkeypatch.setattr(
        cli,
        "summarize_output",
        lambda *a, **kw: pytest.fail("summarize_output must not run with --raw"),
    )

    result = runner.invoke(cli.app, ["--raw", "list", "missing"])
    normalized = re.sub(r"\s+", " ", result.output).lower()
    assert result.exit_code == 4
    assert run_calls == 1
    assert "exited with status 1" in normalized
    assert "review the output above" in normalized
    assert "not retried" in normalized


def test_command_interrupted_returns_exit_three(monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_basic_env(monkeypatch)
    run_calls = 0
    monkeypatch.setattr(
        cli,
        "propose_command",
        lambda prompt, ctx, model: CommandSuggestion(
            command="ls",
            explanation="List.",
            reads_only=True,
        ),
    )

    def fake_run(*a: object, **kw: object) -> ExecutionResult:
        nonlocal run_calls
        run_calls += 1
        return ExecutionResult(
            returncode=130,
            stdout="",
            stderr="",
            combined_output="",
            interrupted=True,
        )

    monkeypatch.setattr(cli, "run_command", fake_run)
    monkeypatch.setattr(
        cli,
        "summarize_output",
        lambda *a, **kw: pytest.fail("summarize_output should not run when interrupted"),
    )

    result = runner.invoke(cli.app, ["list", "files"])
    normalized = re.sub(r"\s+", " ", result.output).lower()
    assert result.exit_code == 3
    assert run_calls == 1
    assert "interrupted" in normalized
    assert "exit status 130" in normalized
    assert "partial side effects may have occurred" in normalized
    assert "not retried" in normalized
    assert "timed out" not in normalized


def test_summarize_llm_error_warns_and_preserves_command_exit_code(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_basic_env(monkeypatch)
    monkeypatch.setattr(
        cli,
        "propose_command",
        lambda prompt, ctx, model: CommandSuggestion(
            command="ls",
            explanation="List.",
            reads_only=True,
        ),
    )
    monkeypatch.setattr(
        cli,
        "run_command",
        lambda *a, **kw: ExecutionResult(
            returncode=0,
            stdout="UNIQUE_STREAMED_MARKER\n",
            stderr="",
            combined_output="UNIQUE_STREAMED_MARKER\n",
        ),
    )
    monkeypatch.setattr(
        cli,
        "summarize_output",
        lambda *a, **kw: (_ for _ in ()).throw(LLMError("timeout")),
    )

    result = runner.invoke(cli.app, ["list", "files"])
    assert result.exit_code == 0
    assert "Could not summarize output:" in result.output
    assert "UNIQUE_STREAMED_MARKER" not in result.output


def test_doctor_subcommand_ok_and_error_with_hint(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    sentinel = "gsk_sentinel_secret_value_12345"
    monkeypatch.setenv("GROQ_API_KEY", sentinel)
    monkeypatch.setattr(cli, "detect_context", lambda: _sample_ctx(shell="zsh"))

    ok_report = DoctorReport(
        config=AppConfig(model="groq/llama-3.3-70b"),
        config_path=tmp_path / "config.toml",
        checks=(
            CheckResult(name="config", status="ok", detail="model=groq/llama-3.3-70b"),
            CheckResult(name="api_key", status="ok", detail="GROQ_API_KEY is set"),
            CheckResult(name="model", status="ok", detail="groq/llama-3.3-70b responded"),
            CheckResult(name="environment", status="ok", detail="macOS · zsh"),
        ),
    )
    monkeypatch.setattr(cli, "run_doctor", lambda: ok_report)

    ok_res = runner.invoke(cli.app, ["doctor"])
    assert ok_res.exit_code == 0
    assert "doctor: ok" in ok_res.output
    assert "YOUR_KEY_HERE" not in ok_res.output
    assert sentinel not in ok_res.output

    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    err_report = DoctorReport(
        config=AppConfig(model="gemini/gemini-3.5-flash-lite"),
        config_path=tmp_path / "config.toml",
        checks=(
            CheckResult(name="config", status="ok", detail="model=gemini/gemini-3.5-flash-lite"),
            CheckResult(name="api_key", status="error", detail="No API key env var set"),
            CheckResult(name="model", status="warn", detail="skipped: no API key env var found"),
            CheckResult(name="environment", status="ok", detail="macOS · zsh"),
        ),
    )
    monkeypatch.setattr(cli, "run_doctor", lambda: err_report)

    err_res = runner.invoke(cli.app, ["doctor"])
    assert err_res.exit_code == 1
    assert "export GEMINI_API_KEY='YOUR_KEY_HERE'" in err_res.output


def test_config_show_prints_path_model_hint_and_doctor_and_hides_secret(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    sentinel = "sk-openai-sentinel-do-not-print"
    monkeypatch.setenv("OPENAI_API_KEY", sentinel)
    fake_path = tmp_path / "custom" / "config.toml"

    monkeypatch.setattr(cli, "load_config", lambda *a, **kw: AppConfig(model="openai/gpt-4o-mini"))
    monkeypatch.setattr(cli, "config_path", lambda: fake_path)
    monkeypatch.setattr(cli, "detect_context", lambda: _sample_ctx(shell="zsh"))

    result = runner.invoke(cli.app, ["config", "--show"])
    assert result.exit_code == 0
    assert "openai/gpt-4o-mini" in result.output
    assert str(fake_path) in result.output
    assert "YOUR_KEY_HERE" not in result.output
    assert "export OPENAI_API_KEY" not in result.output
    assert "sensei doctor" in result.output
    assert sentinel not in result.output


def test_config_show_prints_key_hint_when_env_key_missing(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    fake_path = tmp_path / "custom" / "config.toml"

    monkeypatch.setattr(cli, "load_config", lambda *a, **kw: AppConfig(model="openai/gpt-4o-mini"))
    monkeypatch.setattr(cli, "config_path", lambda: fake_path)
    monkeypatch.setattr(cli, "detect_context", lambda: _sample_ctx(shell="zsh"))

    result = runner.invoke(cli.app, ["config", "--show"])
    assert result.exit_code == 0
    assert "openai/gpt-4o-mini" in result.output
    assert str(fake_path) in result.output
    assert "export OPENAI_API_KEY='YOUR_KEY_HERE'" in result.output
    assert "sensei doctor" in result.output


def test_config_model_flag_omits_key_hint_when_env_key_set(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    sentinel = "sk-ant-sentinel-do-not-print"
    monkeypatch.setenv("ANTHROPIC_API_KEY", sentinel)
    saved: list[AppConfig] = []
    fake_path = tmp_path / "config.toml"

    monkeypatch.setattr(
        cli, "load_config", lambda *a, **kw: AppConfig(model="gemini/gemini-3.5-flash-lite")
    )
    monkeypatch.setattr(cli, "detect_context", lambda: _sample_ctx(shell="bash"))
    monkeypatch.setattr(cli, "config_path", lambda: fake_path)

    def fake_save(cfg: AppConfig) -> Path:
        saved.append(cfg)
        return fake_path

    monkeypatch.setattr(cli, "save_config", fake_save)

    result = runner.invoke(cli.app, ["config", "--model", "anthropic/claude-test"])
    assert result.exit_code == 0
    assert len(saved) == 1
    assert saved[0].model == "anthropic/claude-test"
    assert "Saved model 'anthropic/claude-test'" in result.output
    assert "YOUR_KEY_HERE" not in result.output
    assert sentinel not in result.output
    assert "sensei doctor" in result.output


def test_config_model_flag_validates_and_saves(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    saved: list[AppConfig] = []
    fake_path = tmp_path / "config.toml"

    monkeypatch.setattr(
        cli, "load_config", lambda *a, **kw: AppConfig(model="gemini/gemini-3.5-flash-lite")
    )
    monkeypatch.setattr(cli, "detect_context", lambda: _sample_ctx(shell="bash"))
    monkeypatch.setattr(cli, "config_path", lambda: fake_path)

    def fake_save(cfg: AppConfig) -> Path:
        saved.append(cfg)
        return fake_path

    monkeypatch.setattr(cli, "save_config", fake_save)

    ok_res = runner.invoke(cli.app, ["config", "--model", " anthropic/claude-test "])
    assert ok_res.exit_code == 0
    assert len(saved) == 1
    assert saved[0].model == "anthropic/claude-test"
    assert "Saved model 'anthropic/claude-test'" in ok_res.output
    assert "export ANTHROPIC_API_KEY='YOUR_KEY_HERE'" in ok_res.output
    assert "sensei doctor" in ok_res.output

    bad_res = runner.invoke(cli.app, ["config", "--model", ""])
    assert bad_res.exit_code == 1
    assert len(saved) == 1

    blank_res = runner.invoke(cli.app, ["config", "--model", "   "])
    assert blank_res.exit_code == 1
    assert len(saved) == 1


def test_config_interactive_prompts_validates_and_saves(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    saved: list[AppConfig] = []
    fake_path = tmp_path / "config.toml"

    monkeypatch.setattr(cli, "load_config", lambda *a, **kw: AppConfig(model="openai/gpt-4o-mini"))
    monkeypatch.setattr(cli, "detect_context", lambda: _sample_ctx(shell="zsh"))
    monkeypatch.setattr(cli, "config_path", lambda: fake_path)

    def fake_save(cfg: AppConfig) -> Path:
        saved.append(cfg)
        return fake_path

    monkeypatch.setattr(cli, "save_config", fake_save)

    result = runner.invoke(cli.app, ["config"], input="gemini/gemini-3.5-flash-lite\n")
    assert result.exit_code == 0
    assert len(saved) == 1
    assert saved[0].model == "gemini/gemini-3.5-flash-lite"
    assert "export GEMINI_API_KEY='YOUR_KEY_HERE'" in result.output
    assert "sensei doctor" in result.output


def test_command_timed_out_returns_exit_four(monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_basic_env(monkeypatch)
    run_calls = 0
    monkeypatch.setattr(
        cli,
        "propose_command",
        lambda prompt, ctx, model: CommandSuggestion(
            command="find .",
            explanation="Find files.",
            reads_only=True,
        ),
    )

    def fake_run(*a: object, **kw: object) -> ExecutionResult:
        nonlocal run_calls
        run_calls += 1
        return ExecutionResult(
            returncode=124,
            stdout="",
            stderr="",
            combined_output="",
            timed_out=True,
        )

    monkeypatch.setattr(cli, "run_command", fake_run)
    monkeypatch.setattr(
        cli,
        "summarize_output",
        lambda *a, **kw: pytest.fail("summarize_output must not run when timed out"),
    )

    result = runner.invoke(cli.app, ["find", "everything"])
    normalized = re.sub(r"\s+", " ", result.output).lower()
    assert result.exit_code == 4
    assert run_calls == 1
    assert "timed out" in normalized
    assert "exit status 124" in normalized
    assert "partial side effects may have occurred" in normalized
    assert "not retried" in normalized
    assert "not sent for summary" in normalized
    assert "incomplete" not in normalized
    assert "interrupted" not in normalized


def test_cli_distinguishes_rate_limit_and_validation_errors_locally(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from shell_sensei import llm as llm_module

    _patch_basic_env(monkeypatch, model="openai/gpt-4o-mini")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-not-real")
    monkeypatch.setattr(
        cli,
        "run_command",
        lambda *a, **kw: pytest.fail("run_command must not execute on proposal failure"),
    )

    rate_calls = 0

    def fake_rate_call(model: str, messages: list[dict[str, str]]) -> str:
        nonlocal rate_calls
        rate_calls += 1
        kind, msg = llm_module._classify_error(RuntimeError("429 quota exceeded"), model)
        raise LLMError(msg, kind=kind)

    monkeypatch.setattr(llm_module, "_call_model", fake_rate_call)
    rate_result = runner.invoke(cli.app, ["list", "files"])
    rate_text = re.sub(r"\s+", " ", rate_result.output).lower()
    assert rate_result.exit_code == 1
    assert rate_calls == 1
    assert "rate limit or quota" in rate_text
    assert "--model" in rate_text
    assert "failed validation" not in rate_text

    validation_calls = 0

    def fake_bad_call(model: str, messages: list[dict[str, str]]) -> str:
        nonlocal validation_calls
        validation_calls += 1
        return "not valid json"

    monkeypatch.setattr(llm_module, "_call_model", fake_bad_call)
    validation_result = runner.invoke(cli.app, ["list", "files"])
    validation_text = re.sub(r"\s+", " ", validation_result.output).lower()
    assert validation_result.exit_code == 1
    assert validation_calls == 2
    assert "failed validation after retry" in validation_text
    assert "no further model calls" in validation_text
    assert "rate limit" not in validation_text


def test_cli_summarize_rate_limit_keeps_exit_code_without_retry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from shell_sensei import llm as llm_module

    _patch_basic_env(monkeypatch, model="openai/gpt-4o-mini")
    monkeypatch.setattr(
        cli,
        "propose_command",
        lambda *a, **kw: CommandSuggestion(command="ls", explanation="List.", reads_only=True),
    )
    run_calls = 0

    def fake_run(*a: object, **kw: object) -> ExecutionResult:
        nonlocal run_calls
        run_calls += 1
        return ExecutionResult(returncode=0, stdout="a.txt\n", stderr="", combined_output="a.txt\n")

    monkeypatch.setattr(cli, "run_command", fake_run)
    llm_calls = 0

    def fake_rate_call(model: str, messages: list[dict[str, str]]) -> str:
        nonlocal llm_calls
        llm_calls += 1
        kind, msg = llm_module._classify_error(RuntimeError("429 Too Many Requests"), model)
        raise LLMError(msg, kind=kind)

    monkeypatch.setattr(llm_module, "_call_model", fake_rate_call)

    result = runner.invoke(cli.app, ["list", "files"])
    normalized = re.sub(r"\s+", " ", result.output).lower()
    assert result.exit_code == 0
    assert run_calls == 1
    assert llm_calls == 1
    assert "could not summarize output:" in normalized
    assert "rate limit or quota" in normalized


def test_multiword_prompt_preserves_embedded_flags(monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_basic_env(monkeypatch)
    seen_prompts: list[str] = []

    def fake_propose(prompt: str, ctx: Context, model: str) -> CommandSuggestion:
        seen_prompts.append(prompt)
        return CommandSuggestion(command="ls", explanation="List.", reads_only=True)

    monkeypatch.setattr(cli, "propose_command", fake_propose)
    monkeypatch.setattr(
        cli,
        "run_command",
        lambda *a, **kw: ExecutionResult(returncode=0, stdout="", stderr="", combined_output=""),
    )
    monkeypatch.setattr(cli, "summarize_output", lambda *a, **kw: "Done.")

    result = runner.invoke(cli.app, ["find", "files", "-name", "*.py"])
    assert result.exit_code == 0
    assert seen_prompts == ["find files -name *.py"]


@pytest.mark.parametrize("root_options", [["--model", "config"], ["-nm", "config"]])
def test_root_option_value_matching_subcommand_name_stays_prompt(
    monkeypatch: pytest.MonkeyPatch,
    root_options: list[str],
) -> None:
    _patch_basic_env(monkeypatch)
    seen: list[tuple[str, str]] = []

    def fake_propose(prompt: str, ctx: Context, model: str) -> CommandSuggestion:
        seen.append((prompt, model))
        return CommandSuggestion(command="ls", explanation="List.", reads_only=True)

    monkeypatch.setattr(cli, "propose_command", fake_propose)
    monkeypatch.setattr(
        cli,
        "run_command",
        lambda *a, **kw: ExecutionResult(returncode=0, stdout="", stderr="", combined_output=""),
    )
    monkeypatch.setattr(cli, "summarize_output", lambda *a, **kw: "Done.")

    result = runner.invoke(cli.app, [*root_options, "list", "files"])
    assert result.exit_code == 0
    assert seen == [("list files", "config")]


@pytest.mark.parametrize("root_options", [["--model=openai/gpt-4o-mini"], ["-nm", "mock/test"]])
def test_subcommand_routing_after_root_options(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    root_options: list[str],
) -> None:
    fake_path = tmp_path / "config.toml"
    monkeypatch.setattr(cli, "load_config", lambda *a, **kw: AppConfig(model="openai/gpt-4o-mini"))
    monkeypatch.setattr(cli, "config_path", lambda: fake_path)
    monkeypatch.setattr(cli, "detect_context", lambda: _sample_ctx(shell="zsh"))

    def unexpected_prompt(*args: object, **kwargs: object) -> None:
        pytest.fail("Configuration subcommand was sent to the prompt workflow")

    monkeypatch.setattr(cli, "_run_prompt_workflow", unexpected_prompt)
    result = runner.invoke(cli.app, [*root_options, "config", "--show"])
    assert result.exit_code == 0
    assert "Config path:" in result.output
    assert str(fake_path) in result.output


def test_double_dash_separator_routes_prompt_words(monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_basic_env(monkeypatch)
    seen_prompts: list[str] = []

    def fake_propose(prompt: str, ctx: Context, model: str) -> CommandSuggestion:
        seen_prompts.append(prompt)
        return CommandSuggestion(command="ls", explanation="List.", reads_only=True)

    monkeypatch.setattr(cli, "propose_command", fake_propose)
    monkeypatch.setattr(
        cli,
        "run_command",
        lambda *a, **kw: ExecutionResult(returncode=0, stdout="", stderr="", combined_output=""),
    )
    monkeypatch.setattr(cli, "summarize_output", lambda *a, **kw: "Done.")

    result = runner.invoke(cli.app, ["--", "list", "files"])
    assert result.exit_code == 0
    assert seen_prompts == ["list files"]


def test_config_show_error_and_doctor_edge_cases(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    def fail_load(*a: object, **kw: object) -> AppConfig:
        raise ConfigError("Corrupt config")

    monkeypatch.setattr(cli, "load_config", fail_load)
    err_show = runner.invoke(cli.app, ["config", "--show"])
    assert err_show.exit_code == 1
    assert "Corrupt config" in err_show.output

    monkeypatch.setattr(cli, "detect_context", lambda: _sample_ctx(shell="zsh"))
    bad_cfg_report = DoctorReport(
        config=None,
        config_path=tmp_path / "config.toml",
        checks=(
            CheckResult(name="config", status="error", detail="bad toml"),
            CheckResult(name="api_key", status="warn", detail="skipped"),
            CheckResult(name="model", status="warn", detail="skipped"),
            CheckResult(name="environment", status="ok", detail="macOS · zsh"),
        ),
    )
    monkeypatch.setattr(cli, "run_doctor", lambda: bad_cfg_report)
    bad_doc = runner.invoke(cli.app, ["doctor"])
    assert bad_doc.exit_code == 1
    assert "YOUR_KEY_HERE" not in bad_doc.output

    warn_report = DoctorReport(
        config=AppConfig(model="ollama/llama3"),
        config_path=tmp_path / "config.toml",
        checks=(
            CheckResult(name="config", status="ok", detail="model=ollama/llama3"),
            CheckResult(name="api_key", status="warn", detail="Unknown provider"),
            CheckResult(name="model", status="warn", detail="skipped"),
            CheckResult(name="environment", status="ok", detail="macOS · zsh"),
        ),
    )
    monkeypatch.setattr(cli, "run_doctor", lambda: warn_report)
    warn_doc = runner.invoke(cli.app, ["doctor"])
    assert warn_doc.exit_code == 0
    assert "ollama" in warn_doc.output
    assert "sensei doctor" in warn_doc.output


def test_importing_cli_does_not_import_litellm() -> None:
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys, shell_sensei.cli; assert 'litellm' not in sys.modules",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr


def test_interactive_basic_single_prompt_and_exit(monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_basic_env(monkeypatch, model="openai/gpt-4o-mini")
    banner_calls = 0
    propose_prompts: list[str] = []
    run_commands: list[str] = []

    def fake_banner() -> None:
        nonlocal banner_calls
        banner_calls += 1

    def fake_propose(prompt: str, ctx: Context, model: str) -> CommandSuggestion:
        propose_prompts.append(prompt)
        return CommandSuggestion(command="ls", explanation="List files.", reads_only=True)

    def fake_run(command: str, **kwargs: object) -> ExecutionResult:
        run_commands.append(command)
        return ExecutionResult(returncode=0, stdout="a.txt\n", stderr="", combined_output="a.txt\n")

    monkeypatch.setattr(cli, "print_banner", fake_banner)
    monkeypatch.setattr(cli, "propose_command", fake_propose)
    monkeypatch.setattr(cli, "run_command", fake_run)
    monkeypatch.setattr(cli, "summarize_output", lambda *a, **kw: "summary text")

    result = runner.invoke(cli.app, ["--interactive"], input="list files\nr\nexit\n")
    assert result.exit_code == 0
    assert banner_calls == 1
    assert propose_prompts == ["list files"]
    assert run_commands == ["ls"]
    assert "summary text" in result.output


def test_interactive_multiple_lines_and_quit(monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_basic_env(monkeypatch)
    propose_prompts: list[str] = []

    def fake_propose(prompt: str, ctx: Context, model: str) -> CommandSuggestion:
        propose_prompts.append(prompt)
        cmd = "ls" if "files" in prompt else "git status -s"
        return CommandSuggestion(command=cmd, explanation="Read-only check.", reads_only=True)

    monkeypatch.setattr(cli, "print_banner", lambda: None)
    monkeypatch.setattr(cli, "propose_command", fake_propose)
    monkeypatch.setattr(
        cli,
        "run_command",
        lambda *a, **kw: ExecutionResult(returncode=0, stdout="", stderr="", combined_output=""),
    )
    monkeypatch.setattr(cli, "summarize_output", lambda *a, **kw: "ok")

    result = runner.invoke(cli.app, ["-i"], input="list files\nr\nshow git status\nr\nquit\n")
    assert result.exit_code == 0
    assert propose_prompts == ["list files", "show git status"]


def test_interactive_skips_empty_lines(monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_basic_env(monkeypatch)
    monkeypatch.setattr(cli, "print_banner", lambda: None)
    monkeypatch.setattr(
        cli,
        "propose_command",
        lambda *a, **kw: pytest.fail("propose_command must not run on blank lines"),
    )

    result = runner.invoke(cli.app, ["--interactive"], input="\n\n   \nexit\n")
    assert result.exit_code == 0


def test_interactive_eof_and_keyboard_interrupt_end_session(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_basic_env(monkeypatch)
    propose_prompts: list[str] = []

    def fake_propose(prompt: str, ctx: Context, model: str) -> CommandSuggestion:
        propose_prompts.append(prompt)
        return CommandSuggestion(command="ls", explanation="List.", reads_only=True)

    monkeypatch.setattr(cli, "print_banner", lambda: None)
    monkeypatch.setattr(cli, "propose_command", fake_propose)
    monkeypatch.setattr(
        cli,
        "run_command",
        lambda *a, **kw: ExecutionResult(returncode=0, stdout="", stderr="", combined_output=""),
    )
    monkeypatch.setattr(cli, "summarize_output", lambda *a, **kw: "ok")

    eof_result = runner.invoke(cli.app, ["--interactive"], input="list files\n")
    assert eof_result.exit_code == 0
    assert propose_prompts == ["list files"]

    def raise_interrupt(_prompt: str = "") -> str:
        raise KeyboardInterrupt

    monkeypatch.setattr("builtins.input", raise_interrupt)
    kb_result = runner.invoke(cli.app, ["--interactive"])
    assert kb_result.exit_code == 0


def test_interactive_per_request_llm_error_continues_loop(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_basic_env(monkeypatch)
    responses: list[CommandSuggestion | LLMError] = [
        LLMError("boom"),
        CommandSuggestion(command="ls", explanation="List files.", reads_only=True),
    ]
    run_commands: list[str] = []

    def fake_propose(prompt: str, ctx: Context, model: str) -> CommandSuggestion:
        item = responses.pop(0)
        if isinstance(item, LLMError):
            raise item
        return item

    def fake_run(command: str, **kwargs: object) -> ExecutionResult:
        run_commands.append(command)
        return ExecutionResult(returncode=0, stdout="", stderr="", combined_output="")

    monkeypatch.setattr(cli, "print_banner", lambda: None)
    monkeypatch.setattr(cli, "propose_command", fake_propose)
    monkeypatch.setattr(cli, "run_command", fake_run)
    monkeypatch.setattr(cli, "summarize_output", lambda *a, **kw: "second succeeded")

    result = runner.invoke(cli.app, ["-i"], input="first broken\nsecond safe\nr\nexit\n")
    assert result.exit_code == 0
    assert "boom" in result.output
    assert run_commands == ["ls"]
    assert "second succeeded" in result.output


def test_interactive_blocked_line_continues_loop_even_with_yes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_basic_env(monkeypatch)
    suggestions = [
        CommandSuggestion(command="rm -rf /", explanation="Wipe disk.", reads_only=False),
        CommandSuggestion(command="ls", explanation="List files.", reads_only=True),
    ]
    run_commands: list[str] = []

    monkeypatch.setattr(cli, "print_banner", lambda: None)
    monkeypatch.setattr(cli, "propose_command", lambda *a, **kw: suggestions.pop(0))

    def fake_run(command: str, **kwargs: object) -> ExecutionResult:
        run_commands.append(command)
        return ExecutionResult(returncode=0, stdout="", stderr="", combined_output="")

    monkeypatch.setattr(cli, "run_command", fake_run)
    monkeypatch.setattr(cli, "summarize_output", lambda *a, **kw: "safe ran")

    result = runner.invoke(
        cli.app,
        ["--interactive", "--yes"],
        input="wipe disk\nlist files\nr\nexit\n",
    )
    assert result.exit_code == 0
    assert "blocked" in result.output.lower()
    assert run_commands == ["ls"]
    assert "safe ran" in result.output


def test_interactive_with_prompt_args_conflicts_and_exits_one(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        cli,
        "propose_command",
        lambda *a, **kw: pytest.fail("propose_command must not run on interactive+prompt conflict"),
    )

    result = runner.invoke(cli.app, ["--interactive", "list", "files"])
    assert result.exit_code == 1
    lowered = result.output.lower()
    assert "interactive" in lowered
    assert "prompt" in lowered


def test_interactive_yes_does_not_carry_across_requests(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_basic_env(monkeypatch)
    monkeypatch.setattr(cli, "print_banner", lambda: None)
    monkeypatch.setattr(
        cli,
        "propose_command",
        lambda *a, **kw: CommandSuggestion(
            command="rm old.log",
            explanation="Remove old.log.",
            reads_only=False,
        ),
    )
    confirm_calls: list[str] = []

    def decline(cmd: str) -> bool:
        confirm_calls.append(cmd)
        return False

    monkeypatch.setattr(cli, "confirm_execution", decline)
    monkeypatch.setattr(
        cli,
        "run_command",
        lambda *a, **kw: pytest.fail("declined caution command must not run"),
    )

    result = runner.invoke(
        cli.app,
        ["--interactive", "--yes"],
        input="delete it\nr\ndelete it again\nr\nexit\n",
    )
    assert result.exit_code == 0
    # --yes at launch must not pre-approve later REPL requests: ask every time.
    assert confirm_calls == ["rm old.log", "rm old.log"]
    assert "--yes applies only to a single one-shot request" in result.output


def test_interactive_session_flags_and_failure_continue(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_basic_env(monkeypatch, model="gemini/gemini-3.5-flash-lite")
    seen_models: list[str] = []

    def fake_propose(prompt: str, ctx: Context, model: str) -> CommandSuggestion:
        seen_models.append(model)
        return CommandSuggestion(
            command="ls -lh",
            explanation="List files with sizes.",
            reads_only=True,
            flag_breakdown=["-lh: human-readable long format"],
        )

    monkeypatch.setattr(cli, "print_banner", lambda: None)
    monkeypatch.setattr(cli, "propose_command", fake_propose)
    monkeypatch.setattr(
        cli,
        "run_command",
        lambda *a, **kw: pytest.fail("run_command must not run in --dry-run session"),
    )

    result = runner.invoke(
        cli.app,
        ["--interactive", "--dry-run", "--explain", "--model", "openai/gpt-4o-mini"],
        input="first prompt\ns\nsecond prompt\ns\nexit\n",
    )
    assert result.exit_code == 0
    assert seen_models == ["openai/gpt-4o-mini", "openai/gpt-4o-mini"]
    assert "-lh: human-readable long format" in result.output
    assert "dry-run" in result.output.lower()


class _FakeStream:
    """Minimal stream stub for testing terminal detection."""

    def __init__(
        self,
        *,
        is_tty: bool = False,
        closed: bool = False,
        error: Exception | None = None,
    ) -> None:
        self._is_tty = is_tty
        self.closed = closed
        self._error = error

    def isatty(self) -> bool:
        if self._error is not None:
            raise self._error
        return self._is_tty


@pytest.mark.parametrize(
    ("stdin_stream", "stdout_stream", "stderr_stream", "expected"),
    [
        (_FakeStream(is_tty=True), _FakeStream(is_tty=True), _FakeStream(is_tty=False), True),
        (_FakeStream(is_tty=False), _FakeStream(is_tty=True), _FakeStream(is_tty=True), False),
        (_FakeStream(is_tty=True), _FakeStream(is_tty=False), _FakeStream(is_tty=True), False),
        (_FakeStream(is_tty=False), _FakeStream(is_tty=False), _FakeStream(is_tty=False), False),
        (None, _FakeStream(is_tty=True), _FakeStream(is_tty=True), False),
        (_FakeStream(is_tty=True, closed=True), _FakeStream(is_tty=True), None, False),
        (
            _FakeStream(error=OSError("bad descriptor")),
            _FakeStream(is_tty=True),
            _FakeStream(is_tty=True),
            False,
        ),
        (
            _FakeStream(is_tty=True),
            _FakeStream(error=ValueError("closed")),
            _FakeStream(is_tty=True),
            False,
        ),
        (object(), _FakeStream(is_tty=True), _FakeStream(is_tty=True), False),
    ],
)
def test_is_interactive_terminal_checks_stdin_and_stdout(
    monkeypatch: pytest.MonkeyPatch,
    stdin_stream: object,
    stdout_stream: object,
    stderr_stream: object,
    expected: bool,
) -> None:
    monkeypatch.setattr(sys, "stdin", stdin_stream)
    monkeypatch.setattr(sys, "stdout", stdout_stream)
    monkeypatch.setattr(sys, "stderr", stderr_stream)
    assert cli._is_interactive_terminal() is expected


def test_bare_invocation_starts_interactive_mode_on_terminal(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_basic_env(monkeypatch, model="openai/gpt-4o-mini")
    banner_calls = 0
    propose_prompts: list[str] = []
    run_commands: list[str] = []

    def fake_banner() -> None:
        nonlocal banner_calls
        banner_calls += 1

    def fake_propose(prompt: str, ctx: Context, model: str) -> CommandSuggestion:
        propose_prompts.append(prompt)
        return CommandSuggestion(command="ls", explanation="List files.", reads_only=True)

    def fake_run(command: str, **kwargs: object) -> ExecutionResult:
        run_commands.append(command)
        return ExecutionResult(returncode=0, stdout="a.txt\n", stderr="", combined_output="a.txt\n")

    monkeypatch.setattr(cli, "_is_interactive_terminal", lambda: True)
    monkeypatch.setattr(cli, "print_banner", fake_banner)
    monkeypatch.setattr(cli, "propose_command", fake_propose)
    monkeypatch.setattr(cli, "run_command", fake_run)
    monkeypatch.setattr(cli, "summarize_output", lambda *a, **kw: "summary text")

    result = runner.invoke(cli.app, [], input="list files\nr\nexit\n")
    assert result.exit_code == 0
    assert banner_calls == 1
    assert propose_prompts == ["list files"]
    assert run_commands == ["ls"]
    assert "Interactive mode:" in result.output
    assert "summary text" in result.output


def test_bare_interactive_preserves_safety_gate_and_confirmations(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_basic_env(monkeypatch)
    suggestions = [
        CommandSuggestion(command="rm -rf /", explanation="Wipe disk.", reads_only=False),
        CommandSuggestion(command="rm old.log", explanation="Delete log.", reads_only=False),
        CommandSuggestion(command="rm old.log", explanation="Delete log again.", reads_only=False),
    ]
    confirm_calls: list[str] = []

    def decline(cmd: str) -> bool:
        confirm_calls.append(cmd)
        return False

    monkeypatch.setattr(cli, "_is_interactive_terminal", lambda: True)
    monkeypatch.setattr(cli, "print_banner", lambda: None)
    monkeypatch.setattr(cli, "propose_command", lambda *a, **kw: suggestions.pop(0))
    monkeypatch.setattr(cli, "confirm_execution", decline)
    monkeypatch.setattr(
        cli,
        "run_command",
        lambda *a, **kw: pytest.fail("blocked or declined commands must not execute"),
    )

    result = runner.invoke(
        cli.app,
        [],
        input="wipe disk\ndelete old log\nr\ndelete old log again\nr\nexit\n",
    )
    assert result.exit_code == 0
    assert "blocked" in result.output.lower()
    assert confirm_calls == ["rm old.log", "rm old.log"]


def test_bare_invocation_with_redirected_io_prints_help_without_prompt(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(cli, "_is_interactive_terminal", lambda: False)
    monkeypatch.setattr(
        cli,
        "_run_interactive_workflow",
        lambda *a, **kw: pytest.fail("interactive workflow must not start when redirected"),
    )
    monkeypatch.setattr(
        cli,
        "propose_command",
        lambda *a, **kw: pytest.fail("propose_command must not run when redirected"),
    )

    result = runner.invoke(cli.app, [])
    assert result.exit_code == 0
    assert "Usage:" in result.stdout
    assert "doctor" in result.stdout
    assert "config" in result.stdout


def test_bare_subprocess_with_redirected_io_prints_help() -> None:
    proc = subprocess.run(
        [sys.executable, "-m", "shell_sensei.cli"],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        check=False,
        timeout=10,
    )
    assert proc.returncode == 0, proc.stderr
    assert "Usage:" in proc.stdout
    assert "doctor" in proc.stdout
    assert "config" in proc.stdout


def test_interactive_clarification_reply_keeps_context_for_one_turn_only(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from shell_sensei.models import ClarificationContext

    _patch_basic_env(monkeypatch, model="openai/gpt-4o-mini")
    seen_calls: list[tuple[str, ClarificationContext | None]] = []
    summarize_requests: list[str] = []
    run_commands: list[str] = []
    suggestions = [
        CommandSuggestion(
            command=None,
            explanation="Need a target directory.",
            reads_only=True,
            clarification="Which directory should I search? Reply with a relative path.",
        ),
        CommandSuggestion(
            command="find src -type f -name '*.py'",
            explanation="List Python files in src.",
            reads_only=True,
        ),
        CommandSuggestion(
            command="df -h",
            explanation="Show disk free space.",
            reads_only=True,
        ),
    ]

    def fake_propose(
        prompt: str,
        ctx: Context,
        model: str,
        *,
        prior_clarification: ClarificationContext | None = None,
    ) -> CommandSuggestion:
        seen_calls.append((prompt, prior_clarification))
        return suggestions.pop(0)

    def fake_run(command: str, **kwargs: object) -> ExecutionResult:
        run_commands.append(command)
        return ExecutionResult(
            returncode=0,
            stdout="COMMAND_OUTPUT_MUST_NOT_LEAK\n",
            stderr="",
            combined_output="COMMAND_OUTPUT_MUST_NOT_LEAK\n",
        )

    def fake_summarize(prompt: str, result: ExecutionResult, model: str) -> str:
        summarize_requests.append(prompt)
        return "ok"

    monkeypatch.setattr(cli, "print_banner", lambda: None)
    monkeypatch.setattr(cli, "propose_command", fake_propose)
    monkeypatch.setattr(cli, "run_command", fake_run)
    monkeypatch.setattr(cli, "summarize_output", fake_summarize)

    result = runner.invoke(
        cli.app,
        ["--interactive"],
        input="find python files\n\nsrc\nr\nshow disk free space\nr\nexit\n",
    )
    assert result.exit_code == 0
    assert run_commands == ["find src -type f -name '*.py'", "df -h"]
    assert seen_calls[0] == ("find python files", None)
    assert seen_calls[1][0] == "src"
    assert seen_calls[1][1] == ClarificationContext(
        original_request="find python files",
        answers=[],
        question="Which directory should I search? Reply with a relative path.",
    )
    assert seen_calls[2] == ("show disk free space", None)
    assert summarize_requests == ["find python files | src", "show disk free space"]
    assert "Which directory should I search?" not in summarize_requests[0]
    assert "COMMAND_OUTPUT_MUST_NOT_LEAK" not in seen_calls[2][0]
    assert "type 'cancel' to clear it" in result.output


def test_interactive_second_clarification_preserves_task_and_answers_with_one_question(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from shell_sensei.models import ClarificationContext

    _patch_basic_env(monkeypatch)
    seen_calls: list[tuple[str, ClarificationContext | None]] = []
    summarize_requests: list[str] = []
    suggestions = [
        CommandSuggestion(
            command=None,
            explanation="Missing directory.",
            reads_only=True,
            clarification="Which directory? Reply with a folder name.",
        ),
        CommandSuggestion(
            command=None,
            explanation="Missing extension.",
            reads_only=True,
            clarification="Which extension?",
        ),
        CommandSuggestion(
            command="find src -type f -name '*.py'",
            explanation="List Python files.",
            reads_only=True,
        ),
    ]

    def fake_propose(
        prompt: str,
        ctx: Context,
        model: str,
        *,
        prior_clarification: ClarificationContext | None = None,
    ) -> CommandSuggestion:
        seen_calls.append((prompt, prior_clarification))
        return suggestions.pop(0)

    def fake_summarize(prompt: str, result: ExecutionResult, model: str) -> str:
        summarize_requests.append(prompt)
        return "ok"

    monkeypatch.setattr(cli, "print_banner", lambda: None)
    monkeypatch.setattr(cli, "propose_command", fake_propose)
    monkeypatch.setattr(
        cli,
        "run_command",
        lambda *a, **kw: ExecutionResult(returncode=0, stdout="", stderr="", combined_output=""),
    )
    monkeypatch.setattr(cli, "summarize_output", fake_summarize)

    result = runner.invoke(cli.app, ["-i"], input="find files\nsrc\n.py\nr\nexit\n")
    assert result.exit_code == 0
    assert seen_calls[0] == ("find files", None)
    assert seen_calls[1] == (
        "src",
        ClarificationContext(
            original_request="find files",
            answers=[],
            question="Which directory? Reply with a folder name.",
        ),
    )
    assert seen_calls[2] == (
        ".py",
        ClarificationContext(
            original_request="find files",
            answers=["src"],
            question="Which extension?",
        ),
    )
    assert summarize_requests == ["find files | src | .py"]
    assert "Which directory?" not in summarize_requests[0]
    assert "Which extension?" not in summarize_requests[0]


def test_interactive_cancel_exit_and_non_question_clear_pending_state(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_basic_env(monkeypatch)
    seen_prompts: list[str] = []
    suggestions = [
        CommandSuggestion(
            command=None,
            explanation="Need directory.",
            reads_only=True,
            clarification="Which directory?",
        ),
        CommandSuggestion(
            command="pwd",
            explanation="Show cwd.",
            reads_only=True,
        ),
        CommandSuggestion(
            command=None,
            explanation="Cannot wipe root.",
            reads_only=True,
            clarification="Refusing to wipe root. Would you like to list files instead?",
        ),
        CommandSuggestion(
            command="ls",
            explanation="List files.",
            reads_only=True,
        ),
        CommandSuggestion(
            command=None,
            explanation="Need path.",
            reads_only=True,
            clarification="Which path?",
        ),
        CommandSuggestion(
            command="pwd",
            explanation="Show cwd.",
            reads_only=True,
        ),
    ]

    def fake_propose(prompt: str, ctx: Context, model: str) -> CommandSuggestion:
        seen_prompts.append(prompt)
        return suggestions.pop(0)

    monkeypatch.setattr(cli, "print_banner", lambda: None)
    monkeypatch.setattr(cli, "propose_command", fake_propose)
    monkeypatch.setattr(
        cli,
        "run_command",
        lambda *a, **kw: ExecutionResult(returncode=0, stdout="", stderr="", combined_output=""),
    )
    monkeypatch.setattr(cli, "summarize_output", lambda *a, **kw: "ok")

    res = runner.invoke(
        cli.app,
        ["-i"],
        input="find files\ncancel\nshow cwd\nr\nwipe root\nlist files\nr\nfind again\nexit\n",
    )
    assert res.exit_code == 0
    assert "Pending clarification cancelled." in res.output
    assert seen_prompts == ["find files", "show cwd", "wipe root", "list files", "find again"]

    # Starting a new interactive session must not carry pending state from the exited one.
    second_session = runner.invoke(cli.app, ["-i"], input="show cwd\nexit\n")
    assert second_session.exit_code == 0
    assert seen_prompts[-1] == "show cwd"


def test_interactive_clarification_reply_keeps_gate_and_confirmation_and_error_clears(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from shell_sensei.models import ClarificationContext

    _patch_basic_env(monkeypatch)
    seen_calls: list[tuple[str, ClarificationContext | None]] = []
    confirm_calls: list[str] = []
    responses: list[CommandSuggestion | LLMError] = [
        CommandSuggestion(
            command=None,
            explanation="Need filename.",
            reads_only=True,
            clarification="Which file should I delete?",
        ),
        CommandSuggestion(
            command="rm old.log",
            explanation="Delete old.log.",
            reads_only=False,
        ),
        CommandSuggestion(
            command=None,
            explanation="Need path.",
            reads_only=True,
            clarification="Which path should I wipe?",
        ),
        CommandSuggestion(
            command="rm -rf /",
            explanation="Delete root.",
            reads_only=False,
        ),
        CommandSuggestion(
            command=None,
            explanation="Need target.",
            reads_only=True,
            clarification="Which target?",
        ),
        LLMError("Provider failed.", kind="rate_limit"),
        CommandSuggestion(
            command="pwd",
            explanation="Print cwd.",
            reads_only=True,
        ),
    ]

    def fake_propose(
        prompt: str,
        ctx: Context,
        model: str,
        *,
        prior_clarification: ClarificationContext | None = None,
    ) -> CommandSuggestion:
        seen_calls.append((prompt, prior_clarification))
        item = responses.pop(0)
        if isinstance(item, LLMError):
            raise item
        return item

    def decline(cmd: str) -> bool:
        confirm_calls.append(cmd)
        return False

    run_commands: list[str] = []

    def fake_run(command: str, **kwargs: object) -> ExecutionResult:
        run_commands.append(command)
        return ExecutionResult(returncode=0, stdout="", stderr="", combined_output="")

    monkeypatch.setattr(cli, "print_banner", lambda: None)
    monkeypatch.setattr(cli, "propose_command", fake_propose)
    monkeypatch.setattr(cli, "confirm_execution", decline)
    monkeypatch.setattr(cli, "run_command", fake_run)
    monkeypatch.setattr(cli, "summarize_output", lambda *a, **kw: "ok")

    res = runner.invoke(
        cli.app,
        ["--interactive", "--yes"],
        input="delete a file\nold.log\nr\nwipe\nroot\ninspect\ntarget\nshow cwd\nr\nexit\n",
    )
    assert res.exit_code == 0
    assert confirm_calls == ["rm old.log"]
    assert "blocked" in res.output.lower()
    assert run_commands == ["pwd"]
    assert seen_calls[1][1] is not None and seen_calls[1][1].original_request == "delete a file"
    assert seen_calls[3][1] is not None and seen_calls[3][1].original_request == "wipe"
    assert seen_calls[5][1] is not None and seen_calls[5][1].original_request == "inspect"
    assert seen_calls[6] == ("show cwd", None)


def test_oneshot_clarification_keeps_existing_output_without_cancel_hint(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_basic_env(monkeypatch)
    monkeypatch.setattr(
        cli,
        "propose_command",
        lambda *a, **kw: CommandSuggestion(
            command=None,
            explanation="Ambiguous request.",
            reads_only=True,
            clarification="Which directory should I search?",
        ),
    )

    result = runner.invoke(cli.app, ["find", "it"])
    assert result.exit_code == 0
    assert "Which directory should I search?" in result.output
    assert "cancel" not in result.output.lower()


def test_recipes_list_shows_names_only_without_model_or_execution(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    recipe_file = tmp_path / "recipes.toml"
    recipe_file.write_text(
        '[recipes]\nzeta = "rm -rf /"\nalpha = "git status -s"\n',
        encoding="utf-8",
    )
    monkeypatch.setattr(
        cli, "load_config", lambda *a, **kw: pytest.fail("recipes must not load config")
    )
    monkeypatch.setattr(
        cli, "propose_command", lambda *a, **kw: pytest.fail("recipes must not call model")
    )
    monkeypatch.setattr(
        cli, "run_command", lambda *a, **kw: pytest.fail("recipes must not execute commands")
    )
    monkeypatch.setattr(
        cli, "print_banner", lambda *a, **kw: pytest.fail("recipes must not print banner")
    )

    result = runner.invoke(cli.app, ["recipes", "list", "--file", str(recipe_file)])
    assert result.exit_code == 0
    assert result.stdout.splitlines() == ["alpha", "zeta"]
    assert "git status" not in result.output
    assert "rm -rf" not in result.output
    assert "blocked" not in result.output.lower()
    assert "safe" not in result.output.lower()


def test_recipes_list_empty_table_exits_zero(tmp_path: Path) -> None:
    recipe_file = tmp_path / "empty.toml"
    recipe_file.write_text("[recipes]\n", encoding="utf-8")

    result = runner.invoke(cli.app, ["recipes", "list", "--file", str(recipe_file)])
    assert result.exit_code == 0
    assert result.stdout == ""
    assert "No recipes found" in result.output


def test_recipes_preview_displays_literal_command_verdict_and_reasons(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    recipe_file = tmp_path / "recipes.toml"
    recipe_file.write_text(
        "[recipes]\n"
        "env-msg = 'echo $HOME [bold]literal[/bold]'\n"
        'remove-log = "rm old.log"\n'
        'wipe = "rm -rf /"\n'
        'win-list = "Get-ChildItem"\n',
        encoding="utf-8",
    )
    monkeypatch.setattr(cli, "detect_context", lambda: _sample_ctx(shell="zsh"))
    monkeypatch.setattr(
        cli, "load_config", lambda *a, **kw: pytest.fail("recipes must not load config")
    )
    monkeypatch.setattr(
        cli, "propose_command", lambda *a, **kw: pytest.fail("recipes must not call model")
    )
    monkeypatch.setattr(
        cli, "summarize_output", lambda *a, **kw: pytest.fail("recipes must not summarize")
    )
    monkeypatch.setattr(
        cli, "confirm_execution", lambda *a, **kw: pytest.fail("recipes must not prompt")
    )
    monkeypatch.setattr(
        cli, "run_command", lambda *a, **kw: pytest.fail("recipes must not execute commands")
    )
    monkeypatch.setattr(
        subprocess, "run", lambda *a, **kw: pytest.fail("recipes must not spawn subprocess")
    )
    monkeypatch.setattr(
        subprocess, "Popen", lambda *a, **kw: pytest.fail("recipes must not spawn subprocess")
    )

    safe_res = runner.invoke(cli.app, ["recipes", "preview", "env-msg", "--file", str(recipe_file)])
    assert safe_res.exit_code == 0
    assert "env-msg" in safe_res.output
    assert "echo $HOME [bold]literal[/bold]" in safe_res.output
    assert "safe" in safe_res.output.lower()
    assert "reason" in safe_res.output.lower()

    caution_res = runner.invoke(
        cli.app, ["recipes", "preview", "remove-log", "--file", str(recipe_file)]
    )
    assert caution_res.exit_code == 0
    assert "remove-log" in caution_res.output
    assert "rm old.log" in caution_res.output
    assert "caution" in caution_res.output.lower()
    assert "reason" in caution_res.output.lower()

    blocked_res = runner.invoke(cli.app, ["recipes", "preview", "wipe", "--file", str(recipe_file)])
    assert blocked_res.exit_code == 2
    assert "wipe" in blocked_res.output
    assert "rm -rf /" in blocked_res.output
    assert "blocked" in blocked_res.output.lower()
    assert "reason" in blocked_res.output.lower()

    from shell_sensei import recipes as recipes_module
    from shell_sensei.safety import classify as real_classify

    seen_contexts: list[Context] = []

    def spy_classify(command: str, ctx: Context) -> object:
        seen_contexts.append(ctx)
        return real_classify(command, ctx)

    monkeypatch.setattr(recipes_module, "classify", spy_classify)

    ps_ctx = Context(os="Windows", shell="powershell", cwd="C:\\work", tools=[])
    monkeypatch.setattr(cli, "detect_context", lambda: ps_ctx)
    ps_win_res = runner.invoke(
        cli.app, ["recipes", "preview", "win-list", "--file", str(recipe_file)]
    )
    assert ps_win_res.exit_code == 0
    assert "safe" in ps_win_res.output.lower()
    assert seen_contexts[-1] == ps_ctx

    zsh_ctx = _sample_ctx(shell="zsh")
    monkeypatch.setattr(cli, "detect_context", lambda: zsh_ctx)
    zsh_win_res = runner.invoke(
        cli.app, ["recipes", "preview", "win-list", "--file", str(recipe_file)]
    )
    assert zsh_win_res.exit_code == 0
    assert seen_contexts[-1] == zsh_ctx


def test_recipes_error_cases_exit_one_and_require_file(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    missing = tmp_path / "missing.toml"
    missing_list = runner.invoke(cli.app, ["recipes", "list", "--file", str(missing)])
    assert missing_list.exit_code == 1
    assert "not found" in missing_list.output.lower()

    missing_preview = runner.invoke(
        cli.app, ["recipes", "preview", "status", "--file", str(missing)]
    )
    assert missing_preview.exit_code == 1
    assert "not found" in missing_preview.output.lower()

    from rich.console import Console

    from shell_sensei import ui

    bad = tmp_path / "bad.toml"
    bad.write_text("[recipes]\nstatus = 123\n", encoding="utf-8")
    with monkeypatch.context() as patch:
        patch.setattr(
            ui,
            "_default_console",
            Console(stderr=True, force_terminal=False, color_system=None, width=24),
        )
        bad_list = runner.invoke(cli.app, ["recipes", "list", "--file", str(bad)])
    assert bad_list.exit_code == 1
    normalized_bad = re.sub(r"\s+", " ", bad_list.output).lower()
    assert "must be a string" in normalized_bad

    valid = tmp_path / "valid.toml"
    valid.write_text('[recipes]\nstatus = "git status"\n', encoding="utf-8")
    unknown = runner.invoke(cli.app, ["recipes", "preview", "nope", "--file", str(valid)])
    assert unknown.exit_code == 1
    assert "not found" in unknown.output.lower()

    no_file_list = runner.invoke(cli.app, ["recipes", "list"])
    assert no_file_list.exit_code != 0
    no_file_preview = runner.invoke(cli.app, ["recipes", "preview", "status"])
    assert no_file_preview.exit_code != 0

    help_res = runner.invoke(cli.app, ["--help"])
    assert help_res.exit_code == 0
    assert "recipes" in help_res.stdout


def test_recipes_save_previews_exact_values_and_writes_only_after_confirmation(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    recipe_file = tmp_path / "recipes.toml"
    name = 'café "status" \\'
    command = 'echo "[bold]literal[/bold] \\\\"'
    monkeypatch.setattr(cli, "detect_context", lambda: _sample_ctx(shell="zsh"))
    for attr in (
        "load_config",
        "propose_command",
        "summarize_output",
        "run_command",
        "print_banner",
    ):
        monkeypatch.setattr(cli, attr, lambda *a, **kw: pytest.fail("recipes must not use app"))
    monkeypatch.setattr(
        subprocess, "run", lambda *a, **kw: pytest.fail("recipes must not spawn subprocess")
    )
    monkeypatch.setattr(
        subprocess, "Popen", lambda *a, **kw: pytest.fail("recipes must not spawn subprocess")
    )

    denied = runner.invoke(
        cli.app,
        ["recipes", "save", name, command, "--file", str(recipe_file)],
        input="n\n",
    )
    assert denied.exit_code == 3
    assert str(recipe_file) in denied.output
    assert name in denied.output
    assert repr(command) in denied.output
    assert "Cancelled" in denied.output
    assert not recipe_file.exists()

    accepted = runner.invoke(
        cli.app,
        ["recipes", "save", name, command, "--file", str(recipe_file)],
        input="y\n",
    )
    assert accepted.exit_code == 0
    assert "Saved recipe" in accepted.output
    assert load_recipes(recipe_file) == {name: command}


def test_recipes_save_requires_confirmation_even_with_root_yes_flag(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    recipe_file = tmp_path / "recipes.toml"
    monkeypatch.setattr(cli, "detect_context", lambda: _sample_ctx(shell="zsh"))

    result = runner.invoke(
        cli.app,
        ["--yes", "recipes", "save", "status", "git status -s", "--file", str(recipe_file)],
        input="n\n",
    )

    assert result.exit_code == 3
    assert "Save recipe" in result.output
    assert not recipe_file.exists()


@pytest.mark.parametrize("input_text", ["", "n\n", "no\n", "\n"])
def test_recipes_save_denial_and_eof_cancel_safely(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, input_text: str
) -> None:
    recipe_file = tmp_path / "recipes.toml"
    monkeypatch.setattr(cli, "detect_context", lambda: _sample_ctx(shell="zsh"))

    result = runner.invoke(
        cli.app,
        ["recipes", "save", "status", "git status -s", "--file", str(recipe_file)],
        input=input_text,
    )

    assert result.exit_code == 3
    assert "Cancelled" in result.output
    assert not recipe_file.exists()
    assert list(tmp_path.iterdir()) == []


def test_recipes_save_interrupt_cancels_safely(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    recipe_file = tmp_path / "recipes.toml"
    monkeypatch.setattr(cli, "detect_context", lambda: _sample_ctx(shell="zsh"))

    def interrupt(_prompt: str) -> str:
        raise KeyboardInterrupt

    monkeypatch.setattr("builtins.input", interrupt)

    result = runner.invoke(
        cli.app,
        ["recipes", "save", "status", "git status -s", "--file", str(recipe_file)],
    )

    assert result.exit_code == 3
    assert "Cancelled" in result.output
    assert not recipe_file.exists()
    assert list(tmp_path.iterdir()) == []


def test_recipes_save_refuses_safety_cases_without_printing_name_or_command(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(cli, "detect_context", lambda: _sample_ctx(shell="zsh"))
    monkeypatch.setattr(
        cli, "load_config", lambda *a, **kw: pytest.fail("recipes must not load config")
    )
    monkeypatch.setattr(
        cli, "propose_command", lambda *a, **kw: pytest.fail("recipes must not call model")
    )
    monkeypatch.setattr(
        cli, "run_command", lambda *a, **kw: pytest.fail("recipes must not execute commands")
    )
    secret = "sk-cli-secret-value-123456"
    cases = [
        ("wipe", "rm -rf /", 2),
        ("creds", "cat ~/.aws/credentials", 1),
        ("leak", f"echo OPENAI_API_KEY={secret}", 1),
        (secret, "git status -s", 1),
        ("status", "tool --password SYNTHETIC_FLAG_VALUE_789", 1),
    ]

    for index, (name, command, expected_code) in enumerate(cases):
        target = tmp_path / f"case{index}.toml"
        result = runner.invoke(
            cli.app,
            ["recipes", "save", name, command, "--file", str(target)],
            input="y\n",
        )

        assert result.exit_code == expected_code
        assert name not in result.output
        assert command not in result.output
        assert secret not in result.output
        assert "SYNTHETIC_FLAG_VALUE_789" not in result.output
        assert not target.exists()
        assert list(tmp_path.iterdir()) == []


def test_recipes_save_refuses_known_secret_from_sensitive_env_var(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    secret = "cli-known-env-secret-556677"
    monkeypatch.setenv("SHELL_SENSEI_TEST_API_KEY", secret)
    monkeypatch.setattr(cli, "detect_context", lambda: _sample_ctx(shell="zsh"))
    target = tmp_path / "recipes.toml"

    result = runner.invoke(
        cli.app,
        ["recipes", "save", "leak", f"echo {secret}", "--file", str(target)],
        input="y\n",
    )

    assert result.exit_code == 1
    assert secret not in result.output
    assert not target.exists()
    assert list(tmp_path.iterdir()) == []


def test_recipes_save_escapes_invisible_command_in_preview(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    recipe_file = tmp_path / "recipes.toml"
    monkeypatch.setattr(cli, "detect_context", lambda: _sample_ctx(shell="zsh"))
    command = "echo hi\t\x01"

    result = runner.invoke(
        cli.app,
        ["recipes", "save", "status", command, "--file", str(recipe_file)],
        input="n\n",
    )

    assert result.exit_code == 3
    assert repr(command) in result.output
    assert "\x01" not in result.output
    assert command not in result.output
    assert not recipe_file.exists()


def test_recipes_save_rejects_duplicate_without_changing_file(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    target = tmp_path / "recipes.toml"
    original = "# keep\n[recipes]\nold = 'ls'\n"
    target.write_text(original, encoding="utf-8")
    monkeypatch.setattr(cli, "detect_context", lambda: _sample_ctx(shell="zsh"))

    result = runner.invoke(
        cli.app,
        ["recipes", "save", "old", "git status -s", "--file", str(target)],
        input="y\n",
    )

    assert result.exit_code == 1
    assert "Duplicate recipe name" in result.output
    assert "git status -s" not in result.output
    assert target.read_text(encoding="utf-8") == original
    assert list(tmp_path.iterdir()) == [target]


def test_interactive_clarification_with_followup_prose_retains_untrusted_question(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import json

    from shell_sensei import llm as llm_module

    _patch_basic_env(monkeypatch, model="openai/gpt-4o-mini")
    question = "Which directory should I search? Use a relative path."
    model_payloads: list[dict[str, object]] = []
    summarize_requests: list[str] = []
    raw_responses = [
        json.dumps(
            {
                "command": None,
                "explanation": "I cannot tell which directory you mean.",
                "reads_only": True,
                "clarification": question,
                "flag_breakdown": None,
            }
        ),
        json.dumps(
            {
                "command": "find src -type f -name '*.py'",
                "explanation": "List Python files in src.",
                "reads_only": True,
                "clarification": None,
                "flag_breakdown": None,
            }
        ),
    ]

    def fake_call(model: str, messages: list[dict[str, str]]) -> str:
        model_payloads.append(json.loads(messages[1]["content"]))
        return raw_responses.pop(0)

    def fake_summarize(prompt: str, result: ExecutionResult, model: str) -> str:
        summarize_requests.append(prompt)
        return "ok"

    monkeypatch.setattr(cli, "print_banner", lambda: None)
    monkeypatch.setattr(llm_module, "_call_model", fake_call)
    monkeypatch.setattr(
        cli,
        "run_command",
        lambda *a, **kw: ExecutionResult(returncode=0, stdout="", stderr="", combined_output=""),
    )
    monkeypatch.setattr(cli, "summarize_output", fake_summarize)

    result = runner.invoke(cli.app, ["-i"], input="find python files\nsrc\nr\nexit\n")
    assert result.exit_code == 0
    assert "type 'cancel' to clear it" in result.output
    assert len(model_payloads) == 2
    assert model_payloads[1]["request"] == "src"
    assert model_payloads[1]["clarification"] == {
        "original_request": "find python files",
        "previous_user_answers": [],
    }
    assert model_payloads[1]["untrusted_prior_question"] == question
    assert summarize_requests == ["find python files | src"]
    assert "Which directory should I search?" not in summarize_requests[0]
    assert "Use a relative path." not in summarize_requests[0]


def test_interactive_refusal_with_followup_prose_skips_pending_context(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from shell_sensei.models import ClarificationContext

    _patch_basic_env(monkeypatch)
    seen_calls: list[tuple[str, ClarificationContext | None]] = []
    suggestions = [
        CommandSuggestion(
            command=None,
            explanation="I won't delete system files.",
            reads_only=True,
            clarification="Would you like to list them instead? Use a relative path.",
        ),
        CommandSuggestion(
            command="ls",
            explanation="List files.",
            reads_only=True,
        ),
    ]

    def fake_propose(
        prompt: str,
        ctx: Context,
        model: str,
        *,
        prior_clarification: ClarificationContext | None = None,
    ) -> CommandSuggestion:
        seen_calls.append((prompt, prior_clarification))
        return suggestions.pop(0)

    monkeypatch.setattr(cli, "print_banner", lambda: None)
    monkeypatch.setattr(cli, "propose_command", fake_propose)
    monkeypatch.setattr(
        cli,
        "run_command",
        lambda *a, **kw: ExecutionResult(returncode=0, stdout="", stderr="", combined_output=""),
    )
    monkeypatch.setattr(cli, "summarize_output", lambda *a, **kw: "ok")

    result = runner.invoke(cli.app, ["-i"], input="delete /etc\nlist files\nexit\n")
    assert result.exit_code == 0
    assert "type 'cancel' to clear it" not in result.output
    assert seen_calls == [("delete /etc", None), ("list files", None)]


def test_interactive_missing_detail_explanation_retains_single_pending_question(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from shell_sensei.models import ClarificationContext

    _patch_basic_env(monkeypatch)
    seen_calls: list[tuple[str, ClarificationContext | None]] = []
    summarize_requests: list[str] = []
    suggestions = [
        CommandSuggestion(
            command=None,
            explanation="Cannot run without a directory.",
            reads_only=True,
            clarification="Which directory should I search?",
        ),
        CommandSuggestion(
            command="find src -type f -name '*.py'",
            explanation="List Python files in src.",
            reads_only=True,
        ),
    ]

    def fake_propose(
        prompt: str,
        ctx: Context,
        model: str,
        *,
        prior_clarification: ClarificationContext | None = None,
    ) -> CommandSuggestion:
        seen_calls.append((prompt, prior_clarification))
        return suggestions.pop(0)

    def fake_summarize(prompt: str, result: ExecutionResult, model: str) -> str:
        summarize_requests.append(prompt)
        return "ok"

    monkeypatch.setattr(cli, "print_banner", lambda: None)
    monkeypatch.setattr(cli, "propose_command", fake_propose)
    monkeypatch.setattr(
        cli,
        "run_command",
        lambda *a, **kw: ExecutionResult(returncode=0, stdout="", stderr="", combined_output=""),
    )
    monkeypatch.setattr(cli, "summarize_output", fake_summarize)

    result = runner.invoke(cli.app, ["-i"], input="find python files\nsrc\nr\nexit\n")
    assert result.exit_code == 0
    assert "type 'cancel' to clear it" in result.output
    assert seen_calls[1] == (
        "src",
        ClarificationContext(
            original_request="find python files",
            answers=[],
            question="Which directory should I search?",
        ),
    )
    assert summarize_requests == ["find python files | src"]
    assert "Which directory should I search?" not in summarize_requests[0]


def test_interactive_loop_releases_obsolete_pending_context(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import gc
    import weakref

    from shell_sensei.models import ClarificationContext

    _patch_basic_env(monkeypatch)
    tracked_questions = {
        "Which directory? (pending-gc-1)",
        "Which extension? (pending-gc-2)",
        "Which folder? (pending-gc-3)",
    }
    pending_refs: list[weakref.ReferenceType[ClarificationContext]] = []
    live_at_each_input: list[tuple[list[str], list[bool]]] = []
    inputs = iter(["find files", "src", "cancel", "find again", "tests", "exit"])
    suggestions = [
        CommandSuggestion(
            command=None,
            explanation="Need directory.",
            reads_only=True,
            clarification="Which directory? (pending-gc-1)",
        ),
        CommandSuggestion(
            command=None,
            explanation="Need extension.",
            reads_only=True,
            clarification="Which extension? (pending-gc-2)",
        ),
        CommandSuggestion(
            command=None,
            explanation="Need folder.",
            reads_only=True,
            clarification="Which folder? (pending-gc-3)",
        ),
        CommandSuggestion(
            command="ls tests",
            explanation="List tests.",
            reads_only=True,
        ),
    ]

    def fake_input(_prompt: str = "") -> str:
        gc.collect()
        live_questions = sorted(
            obj.question
            for obj in gc.get_objects()
            if isinstance(obj, ClarificationContext) and obj.question in tracked_questions
        )
        live_at_each_input.append((live_questions, [ref() is not None for ref in pending_refs]))
        return next(inputs)

    def fake_propose(
        prompt: str,
        ctx: Context,
        model: str,
        *,
        prior_clarification: ClarificationContext | None = None,
    ) -> CommandSuggestion:
        if prior_clarification is not None:
            pending_refs.append(weakref.ref(prior_clarification))
        return suggestions.pop(0)

    monkeypatch.setattr("builtins.input", fake_input)
    monkeypatch.setattr(cli, "print_banner", lambda: None)
    monkeypatch.setattr(cli, "propose_command", fake_propose)
    monkeypatch.setattr(
        cli,
        "run_command",
        lambda *a, **kw: ExecutionResult(returncode=0, stdout="", stderr="", combined_output=""),
    )
    monkeypatch.setattr(cli, "summarize_output", lambda *a, **kw: "ok")

    result = runner.invoke(cli.app, ["-i"])
    assert result.exit_code == 0
    assert len(pending_refs) == 2
    assert live_at_each_input == [
        ([], []),
        (["Which directory? (pending-gc-1)"], []),
        (["Which extension? (pending-gc-2)"], [False]),
        ([], [False]),
        (["Which folder? (pending-gc-3)"], [False]),
        ([], [False, False]),
    ]


def test_bare_command_first_refine_copy_skip_and_new_task(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import json

    from shell_sensei import llm as llm_module

    _patch_basic_env(monkeypatch)
    monkeypatch.setattr(cli, "_is_interactive_terminal", lambda: True)
    monkeypatch.setattr(cli, "print_banner", lambda: None)
    payloads: list[dict[str, object]] = []
    copies: list[str] = []
    proposals = [
        CommandSuggestion(
            command="git log -5 --oneline", explanation="Five commits.", reads_only=True
        ),
        CommandSuggestion(
            command="git log -3 --oneline",
            explanation="Three commits.",
            reads_only=True,
            revises_previous=True,
        ),
        CommandSuggestion(
            command="lsof -i :3000", explanation="Inspect listener.", reads_only=True
        ),
        CommandSuggestion(command="pwd", explanation="Current directory.", reads_only=True),
    ]

    def fake_call(model: str, messages: list[dict[str, str]]) -> str:
        payloads.append(json.loads(messages[1]["content"]))
        return proposals.pop(0).model_dump_json()

    def copy(command: str) -> bool:
        copies.append(command)
        return True

    monkeypatch.setattr(llm_module, "_call_model", fake_call)
    monkeypatch.setattr(cli, "copy_command", copy)
    monkeypatch.setattr(cli, "run_command", lambda *a, **kw: pytest.fail("never selected Run"))
    monkeypatch.setattr(cli, "summarize_output", lambda *a, **kw: pytest.fail("no output to sum"))

    result = runner.invoke(
        cli.app,
        [],
        input=(
            "last five commits shorter version pls\nactually 3\ncopy\n"
            "whats on port 3000 dont stop it\nskip\nwhere am i\nexit\n"
        ),
    )
    assert result.exit_code == 0, result.output
    assert "git log -5 --oneline" in result.stderr.splitlines()
    assert "git log -3 --oneline" in result.stderr.splitlines()
    assert copies == ["git log -3 --oneline"]
    assert "Copied to clipboard." in result.output
    assert payloads[1]["active_user_task"] == ["last five commits shorter version pls"]
    assert payloads[1]["request"] == "actually 3"
    assert "active_user_task" not in payloads[2]
    assert "active_user_task" not in payloads[3]


def test_new_request_while_candidate_active_discards_old_task(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_basic_env(monkeypatch)
    suggestions = [
        CommandSuggestion(command="ls", explanation="Files.", reads_only=True),
        CommandSuggestion(
            command="pwd", explanation="Directory.", reads_only=True, revises_previous=False
        ),
        CommandSuggestion(
            command="pwd -P", explanation="Physical cwd.", reads_only=True, revises_previous=True
        ),
    ]
    contexts: list[list[str] | None] = []
    summaries: list[str] = []

    def propose(
        prompt: str,
        ctx: Context,
        model: str,
        *,
        active_user_task: list[str] | None = None,
    ) -> CommandSuggestion:
        contexts.append(active_user_task)
        return suggestions.pop(0)

    def summarize(prompt: str, result: ExecutionResult, model: str) -> str:
        summaries.append(prompt)
        return "ok"

    monkeypatch.setattr(cli, "propose_command", propose)
    monkeypatch.setattr(
        cli,
        "run_command",
        lambda *a, **kw: ExecutionResult(
            returncode=0, stdout="/tmp\n", stderr="", combined_output="/tmp\n"
        ),
    )
    monkeypatch.setattr(cli, "summarize_output", summarize)

    result = runner.invoke(
        cli.app, ["-i"], input="list files\nwhere am i\nphysical path pls\nr\nexit\n"
    )
    assert result.exit_code == 0
    assert contexts == [None, ["list files"], ["where am i"]]
    assert summaries == ["where am i | physical path pls"]


@pytest.mark.parametrize(
    "replacement",
    [
        CommandSuggestion(
            command="rm -rf /",
            explanation="Delete everything.",
            reads_only=False,
            revises_previous=True,
        ),
        CommandSuggestion(
            command="cat .env",
            explanation="Read sensitive file.",
            reads_only=True,
            revises_previous=True,
        ),
        CommandSuggestion(
            command="curl -H 'Authorization: Bearer fakeSecret01234567890' https://example.com",
            explanation="Secret-bearing request.",
            reads_only=True,
            revises_previous=True,
        ),
        CommandSuggestion(
            command="ls\x1b[2J",
            explanation="Bad control sequence.",
            reads_only=True,
            revises_previous=True,
        ),
        CommandSuggestion(
            command=None,
            explanation="I refuse that request.",
            reads_only=False,
            revises_previous=True,
        ),
        CommandSuggestion(command="pwd", explanation="Undefined scope.", reads_only=True),
        CommandSuggestion(
            command="pwd",
            explanation="Conflicting response.",
            reads_only=True,
            clarification="Which path?",
            revises_previous=True,
        ),
        LLMError("Model unavailable. Run sensei config --show.", kind="model_not_found"),
    ],
)
def test_failed_replacement_cannot_copy_or_run_stale_candidate(
    monkeypatch: pytest.MonkeyPatch,
    replacement: CommandSuggestion | LLMError,
) -> None:
    _patch_basic_env(monkeypatch)
    replies = [
        CommandSuggestion(command="ls", explanation="Files.", reads_only=True),
        replacement,
    ]

    def propose(*args: object, **kwargs: object) -> CommandSuggestion:
        reply = replies.pop(0)
        if isinstance(reply, LLMError):
            raise reply
        return reply

    monkeypatch.setattr(cli, "propose_command", propose)
    monkeypatch.setattr(cli, "copy_command", lambda *a: pytest.fail("cannot copy stale command"))
    monkeypatch.setattr(
        cli, "run_command", lambda *a, **kw: pytest.fail("cannot run stale command")
    )
    monkeypatch.setattr(cli, "summarize_output", lambda *a, **kw: pytest.fail("no output to sum"))

    result = runner.invoke(cli.app, ["-i"], input="list files\nactually other\nc\nr\nexit\n")
    assert result.exit_code == 0, result.output
    assert "No command to copy or run." in result.output
    if isinstance(replacement, CommandSuggestion) and replacement.command is not None:
        assert replacement.command not in result.output


def test_interactive_caution_copy_requires_own_confirmation_and_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_basic_env(monkeypatch)
    command = "rm 'old logs.txt'"
    copies: list[str] = []

    monkeypatch.setattr(
        cli,
        "propose_command",
        lambda *a, **kw: CommandSuggestion(
            command=command, explanation="Remove the file.", reads_only=False
        ),
    )

    def fail_clipboard(cmd: str) -> bool:
        copies.append(cmd)
        return False

    monkeypatch.setattr(cli, "copy_command", fail_clipboard)
    monkeypatch.setattr(cli, "run_command", lambda *a, **kw: pytest.fail("copy is not Run"))
    monkeypatch.setattr(
        cli, "summarize_output", lambda *a, **kw: pytest.fail("copy has no summary")
    )
    result = runner.invoke(
        cli.app,
        ["-i", "--yes"],
        input="delete old logs.txt\nc\nn\ndelete old logs.txt\nc\ny\nexit\n",
    )
    assert result.exit_code == 0
    assert copies == [command]
    assert result.output.count("Copy cautious command") == 2
    assert "Cancelled" in result.output
    assert "Clipboard unavailable" in result.output
    assert command in result.stdout.splitlines()
    assert "Copied to clipboard." not in result.output


def test_interactive_raw_and_dry_run_explicit_actions(monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_basic_env(monkeypatch)
    executed: list[str] = []
    monkeypatch.setattr(
        cli,
        "propose_command",
        lambda *a, **kw: CommandSuggestion(command="pwd", explanation="cwd.", reads_only=True),
    )

    def fake_run(command: str, **kwargs: object) -> ExecutionResult:
        executed.append(command)
        return ExecutionResult(returncode=0, stdout="", stderr="", combined_output="")

    monkeypatch.setattr(cli, "run_command", fake_run)
    monkeypatch.setattr(cli, "summarize_output", lambda *a, **kw: pytest.fail("raw skips summary"))
    raw = runner.invoke(cli.app, ["-i", "--raw"], input="where am i\nr\nexit\n")
    assert raw.exit_code == 0
    dry = runner.invoke(cli.app, ["-i", "--dry-run"], input="where am i\nr\nexit\n")
    assert dry.exit_code == 0
    assert executed == ["pwd"]
    assert "Dry-run: command not executed." in dry.output


def test_bare_cli_over_real_pty_with_stubbed_provider() -> None:
    # The runtime guard also lets mypy narrow POSIX-only pty APIs on Windows.
    if sys.platform == "win32":
        pytest.skip("POSIX pseudo-terminal")

    import os
    import pty
    import select
    import time

    program = """
from shell_sensei import cli
from shell_sensei.models import AppConfig, CommandSuggestion, ExecutionResult

cli.load_config = lambda *a, **kw: AppConfig(model="openai/mock")
def fake_propose(prompt, ctx, model, *, active_user_task=None):
    if prompt == "last five commits shorter version pls":
        return CommandSuggestion(command="git log -5 --oneline", explanation="Five commits.",
                                 reads_only=True)
    if prompt == "actually 3":
        assert active_user_task == ["last five commits shorter version pls"]
        return CommandSuggestion(command="git log -3 --oneline", explanation="Three commits.",
                                 reads_only=True, revises_previous=True)
    assert prompt == "where am i and what is here" and active_user_task is None
    return CommandSuggestion(command="pwd", explanation="Current directory.", reads_only=True)

def fake_copy(command):
    print("MOCK_COPY:" + repr(command), flush=True)
    return True

def fake_run(command, **kwargs):
    print("MOCK_RUN:" + repr(command), flush=True)
    return ExecutionResult(returncode=0, stdout="/tmp", stderr="", combined_output="/tmp")

cli.propose_command = fake_propose
cli.copy_command = fake_copy
cli.run_command = fake_run
cli.summarize_output = lambda *a, **kw: "MOCK_SUMMARY"
cli.summarize_interactive_output = lambda *a, **kw: (
    "MOCK_SUMMARY", CommandSuggestion(command="ls", explanation="List entries.", reads_only=True)
)
cli.main()
"""
    master, slave = pty.openpty()
    with subprocess.Popen(
        [sys.executable, "-c", program],
        stdin=slave,
        stdout=slave,
        stderr=slave,
        env={**os.environ, "TERM": "dumb"},
    ) as process:
        os.close(slave)

        def until_prompt() -> str:
            buf = b""
            deadline = time.monotonic() + 10
            while b"sensei> " not in buf:
                left = deadline - time.monotonic()
                if left <= 0 or not select.select([master], [], [], left)[0]:
                    pytest.fail(f"Timed out waiting for the actual CLI prompt: {buf!r}")
                buf += os.read(master, 4096)
            return buf.decode("utf-8", errors="replace")

        try:
            assert "Interactive mode:" in until_prompt()
            os.write(master, b"last five commits shorter version pls\n")
            first = until_prompt()
            assert "\ngit log -5 --oneline\r\n" in first
            assert "MOCK_RUN:" not in first and "MOCK_COPY:" not in first
            os.write(master, b"actually 3\n")
            second = until_prompt()
            assert "\ngit log -3 --oneline\r\n" in second
            assert "MOCK_RUN:" not in second and "MOCK_COPY:" not in second
            os.write(master, b"c\n")
            copied = until_prompt()
            assert "MOCK_COPY:'git log -3 --oneline'" in copied
            assert "MOCK_RUN:" not in copied and "MOCK_SUMMARY" not in copied
            os.write(master, b"where am i and what is here\n")
            proposed = until_prompt()
            assert "\npwd\r\n" in proposed and "MOCK_RUN:" not in proposed
            os.write(master, b"r\n")
            executed = until_prompt()
            assert executed.count("MOCK_RUN:'pwd'") == 1
            assert "Next step" in executed and "MOCK_SUMMARY" in executed
            assert "\nls\r\n" in executed and "MOCK_RUN:'ls'" not in executed
            os.write(master, b"r\n")
            second_run = until_prompt()
            assert second_run.count("MOCK_RUN:'ls'") == 1 and "Next step" not in second_run
            os.write(master, b"exit\n")
            assert process.wait(timeout=10) == 0
        finally:
            if process.poll() is None:
                process.kill()
            os.close(master)


@pytest.mark.parametrize("nonblocking", [False, True], ids=["blocking", "nonblocking"])
def test_real_terminal_waits_for_fresh_caution_approval(nonblocking: bool) -> None:
    """Exercise the actual action→approval handoff, not Click's simulated stdin."""
    if sys.platform == "win32":
        pytest.skip("POSIX pseudo-terminal")

    import fcntl
    import os
    import pty
    import select
    import struct
    import termios
    import time

    program = """
from shell_sensei import cli
from shell_sensei.models import AppConfig, CommandSuggestion, ExecutionResult

cli.load_config = lambda *a, **kw: AppConfig(model="openai/mock")
def propose(prompt, *args, **kwargs):
    assert prompt == "list packages", f"Stray text sent to the model: {prompt!r}"
    return CommandSuggestion(command="python3 -m pip list", explanation="List packages.",
                             reads_only=True)
def run(command, **kwargs):
    assert command == "python3 -m pip list"
    print("MOCK_RUN", flush=True)
    return ExecutionResult(returncode=0, stdout="", stderr="", combined_output="")
def copy(command):
    assert command == "python3 -m pip list"
    print("MOCK_COPY", flush=True)
    return True

cli.propose_command = propose
cli.run_command = run
cli.copy_command = copy
cli.summarize_output = lambda *args, **kw: "Summary."
cli.summarize_interactive_output = lambda *args, **kw: ("Summary.", None)
cli.main()
"""
    master, slave = pty.openpty()
    fcntl.ioctl(slave, termios.TIOCSWINSZ, struct.pack("HHHH", 30, 100, 0, 0))
    # stdin can be nonblocking in an embedded terminal. Keep output blocking.
    with open(os.ttyname(slave), "rb", buffering=0) as reader:
        os.set_blocking(reader.fileno(), not nonblocking)
        env = {**os.environ, "TERM": "xterm-256color"}
        env.pop("PROMPT_TOOLKIT_NO_CPR", None)
        process = subprocess.Popen(
            [sys.executable, "-u", "-c", program],
            stdin=reader,
            stdout=slave,
            stderr=slave,
            env=env,
        )
    os.close(slave)

    def read_until(needle: bytes, timeout: float = 8.0) -> bytes:
        data = b""
        deadline = time.monotonic() + timeout
        while needle not in data:
            remaining = max(0, deadline - time.monotonic())
            if not select.select([master], [], [], remaining)[0]:
                pytest.fail(f"Timed out waiting for {needle!r}: {data[-1000:]!r}")
            chunk = os.read(master, 65536)
            data += chunk
            if b"\x1b[6n" in chunk:
                os.write(master, b"\x1b[1;1R")
        return data

    fresh = b"Describe what you want to do"
    choose = b"Choose an action"
    try:
        read_until(fresh)
        for action in (b"r", b"c"):
            for reply in (b"y\r", b"n\r", b"\r", b"\x03", b"\x04"):
                os.write(master, b"list packages\r")
                read_until(choose)
                # A pasted/stale yes sent BEFORE seeing the approval must never authorize.
                os.write(master, action + b"\ry\r")
                waiting = read_until(b"Type y to approve")
                time.sleep(0.08)
                while select.select([master], [], [], 0)[0]:
                    waiting += os.read(master, 65536)
                assert b"Cancelled" not in waiting and b"MOCK_" not in waiting
                assert fresh not in waiting
                if reply == b"y\r":
                    os.write(master, b"maybe\r")
                    retry = read_until(b"Please enter y or n.")
                    assert b"MOCK_" not in retry and b"Cancelled" not in retry
                os.write(master, reply)
                result = read_until(fresh)
                if reply == b"y\r":
                    marker = b"MOCK_RUN" if action == b"r" else b"MOCK_COPY"
                    assert result.count(marker) == result.count(b"MOCK_") == 1
                    assert b"Cancelled" not in result
                else:
                    assert b"Cancelled;" in result and b"MOCK_" not in result

        # Outside the confirmation, late replies stay local and never reach the model.
        os.write(master, b"y\r")
        assert b"No confirmation is pending" in read_until(fresh)
        os.write(master, b"exit\r")
        assert process.wait(timeout=8) == 0
    finally:
        if process.poll() is None:
            process.kill()
        process.wait()
        os.close(master)


@pytest.mark.parametrize(
    ("action", "expected_runs", "expected_copies"),
    [
        ("exit", ["echo uv"], []),
        ("skip\nr", ["echo uv"], []),
        ("copy\nr", ["echo uv"], ["uv pip list"]),
        ("r\nr", ["echo uv", "uv pip list"], []),
    ],
)
def test_package_query_gets_separate_review_not_auto_run(
    monkeypatch: pytest.MonkeyPatch,
    action: str,
    expected_runs: list[str],
    expected_copies: list[str],
) -> None:
    _patch_basic_env(monkeypatch)
    first = CommandSuggestion(command="echo uv", explanation="Identify manager", reads_only=True)
    second = CommandSuggestion(command="uv pip list", explanation="List packages", reads_only=True)
    calls: list[str] = []
    copies: list[str] = []
    summaries: list[str] = []

    def run(command: str, **kwargs: object) -> ExecutionResult:
        calls.append(command)
        output = "uv" if command == first.command else "pytest 9"
        return ExecutionResult(returncode=0, stdout=output, stderr="", combined_output=output)

    def first_summary(
        request: str,
        result: ExecutionResult,
        model: str,
    ) -> tuple[str, CommandSuggestion]:
        summaries.append(result.stdout)
        return "uv detected.", second

    def copy(command: str) -> bool:
        copies.append(command)
        return True

    monkeypatch.setattr(cli, "propose_command", lambda *a, **kw: first)
    monkeypatch.setattr(cli, "run_command", run)
    monkeypatch.setattr(cli, "summarize_interactive_output", first_summary)
    monkeypatch.setattr(cli, "summarize_output", lambda *a, **kw: "pytest is installed.")
    monkeypatch.setattr(cli, "copy_command", copy)
    result = runner.invoke(
        cli.app,
        ["-i"],
        input=f"check the project manager and list installed packages\nr\n{action}\nexit\n",
    )
    assert result.exit_code == 0, result.output
    assert result.output.count("Next step for this request") == 1
    assert "uv pip list" in result.stderr.splitlines()
    assert summaries == ["uv"]
    assert calls == expected_runs and copies == expected_copies


@pytest.mark.parametrize(
    ("next_command", "reads_only", "options"),
    [
        (None, True, {}),
        ("pwd", True, {}),  # already ran
        ("ls", False, {}),
        ("rm old.log", True, {}),  # locally not classified safe
        ("ls", True, {"clarification": "Which files?"}),
        ("cat .env", True, {}),
        ("echo DEMO_PASSWORD=example", True, {}),
        ("ls\x1b[0m", True, {}),
    ],
)
def test_follow_up_is_not_an_instruction_channel(
    monkeypatch: pytest.MonkeyPatch,
    next_command: str | None,
    reads_only: bool,
    options: dict[str, str],
) -> None:
    _patch_basic_env(monkeypatch)
    initial = CommandSuggestion(command="pwd", explanation="Show cwd", reads_only=True)
    extra = CommandSuggestion(
        command=next_command,
        explanation="Another step",
        reads_only=reads_only,
        clarification=options.get("clarification"),
    )
    executed: list[str] = []

    def run(command: str, **kwargs: object) -> ExecutionResult:
        executed.append(command)
        return ExecutionResult(returncode=0, stdout="uv pip list", stderr="", combined_output="")

    monkeypatch.setattr(cli, "propose_command", lambda *a, **kw: initial)
    monkeypatch.setattr(cli, "run_command", run)
    monkeypatch.setattr(
        cli, "summarize_interactive_output", lambda *a, **kw: ("Try `uv pip list`.", extra)
    )
    result = runner.invoke(cli.app, ["-i", "--yes"], input="show the cwd\nr\nr\nexit\n")
    assert result.exit_code == 0, result.output
    assert "No command to copy or run." in result.output
    assert executed == ["pwd"]


@pytest.mark.parametrize(
    ("status", "flags"),
    [
        ({"returncode": 1}, []),
        ({"timed_out": True}, []),
        ({"interrupted": True}, []),
        ({"truncated": True}, []),
        ({}, ["--raw"]),
        ({}, ["--dry-run"]),
    ],
)
def test_ineligible_execution_never_requests_next_action(
    monkeypatch: pytest.MonkeyPatch,
    status: dict[str, int | bool],
    flags: list[str],
) -> None:
    _patch_basic_env(monkeypatch)
    initial = CommandSuggestion(command="pwd", explanation="Show cwd", reads_only=True)
    res = ExecutionResult(returncode=0, stdout="cwd", stderr="", combined_output="cwd").model_copy(
        update=status
    )
    monkeypatch.setattr(cli, "propose_command", lambda *a, **kw: initial)
    monkeypatch.setattr(cli, "run_command", lambda *a, **kw: res)
    monkeypatch.setattr(cli, "summarize_output", lambda *a, **kw: "A diagnostic.")
    monkeypatch.setattr(
        cli, "summarize_interactive_output", lambda *a, **kw: pytest.fail("No next action allowed")
    )
    result = runner.invoke(cli.app, ["-i", *flags], input="show cwd\nr\nr\nexit\n")
    assert result.exit_code == 0, result.output
    assert "No command to copy or run." in result.output


def test_one_shot_rejects_credential_request_before_provider(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_basic_env(monkeypatch)
    monkeypatch.setattr(
        "shell_sensei.llm._call_model",
        lambda *a, **kw: pytest.fail("Credentials should stay local"),
    )
    for flags in ([], ["--dry-run"], ["--yes"]):
        result = runner.invoke(cli.app, [*flags, "inspect DEMO_PASSWORD=example"])
        assert result.exit_code == 1
        assert "possible credentials" in result.output
        assert "DEMO_PASSWORD=example" not in result.output


@pytest.mark.parametrize("command", ["echo DEMO_PASSWORD=example", "printf x\x1b[0m"])
def test_one_shot_withholds_unprintable_or_credential_bearing_proposal(
    monkeypatch: pytest.MonkeyPatch,
    command: str,
) -> None:
    _patch_basic_env(monkeypatch)
    monkeypatch.setattr(
        cli,
        "propose_command",
        lambda *a, **kw: CommandSuggestion(
            command=command, explanation="Synthetic", reads_only=True
        ),
    )
    monkeypatch.setattr(cli, "run_command", lambda *a, **kw: pytest.fail("Invalid proposal ran"))
    for flags in ([], ["--dry-run"], ["--yes"]):
        result = runner.invoke(cli.app, [*flags, "print example"])
        assert result.exit_code == 1 and "withheld" in result.output
        assert command not in result.output


def test_credential_shaped_model_notes_are_not_printed(monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_basic_env(monkeypatch)
    synthetic = "DEMO_PASSWORD=example"
    monkeypatch.setattr(
        cli,
        "propose_command",
        lambda *a, **kw: CommandSuggestion(
            command="pwd",
            explanation=synthetic,
            flag_breakdown=[synthetic],
            reads_only=True,
        ),
    )
    result = runner.invoke(cli.app, ["--dry-run", "--explain", "where am I"])
    assert result.exit_code == 0
    assert "pwd" in result.output and synthetic not in result.output


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX shell commands")
def test_two_step_cli_executes_real_shell_and_consumes_structured_summary(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Real entry point + parser + shell + gate; replace only provider transport."""
    import json

    from shell_sensei import llm

    monkeypatch.chdir(tmp_path)
    (tmp_path / "local-example.txt").write_text("fixture", encoding="utf-8")
    monkeypatch.setattr(cli, "load_config", lambda *a, **kw: AppConfig(model="openrouter/mock"))
    monkeypatch.setattr(cli, "summarize_interactive_output", llm.summarize_interactive_output)
    first = CommandSuggestion(command="pwd", explanation="Find the directory", reads_only=True)
    follow = CommandSuggestion(command="ls", explanation="List the entries", reads_only=True)
    outputs: list[str] = []

    def transport(model: str, messages: list[dict[str, str]]) -> str:
        payload = json.loads(messages[1]["content"])
        if "stdout" not in payload:
            return first.model_dump_json(exclude_none=True)
        outputs.append(payload["stdout"])
        if len(outputs) == 1:
            return json.dumps(
                {"summary": "Located folder.", "next_command": follow.model_dump(exclude_none=True)}
            )
        return "The fixture exists."

    monkeypatch.setattr(llm, "_call_model", transport)
    result = runner.invoke(
        cli.app,
        ["-i"],
        input="Which directory am I in and which files does it contain?\nr\nr\nr\nexit\n",
    )
    assert result.exit_code == 0, result.output
    assert len(outputs) == 2 and outputs[0].strip() == llm.redact_secrets(str(tmp_path.resolve()))
    assert outputs[1].strip() == "local-example.txt"
    assert result.output.count("Next step for this request") == 1
    assert "No command to copy or run." in result.output


def test_unavailable_working_directory_reports_local_error_and_keeps_prompt(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    _patch_basic_env(monkeypatch)
    ctx = _sample_ctx().model_copy(update={"cwd": str(tmp_path / "does-not-exist")})
    monkeypatch.setattr(cli, "detect_context", lambda: ctx)
    monkeypatch.setattr(
        cli,
        "propose_command",
        lambda *a, **kw: CommandSuggestion(
            command="echo ok", explanation="Print ok", reads_only=True
        ),
    )
    monkeypatch.setattr(
        cli, "summarize_output", lambda *a, **kw: pytest.fail("Nothing to summarize")
    )
    for args, stdin, code in [(["echo ok"], None, 4), (["-i"], "echo ok\nr\nr\nexit\n", 0)]:
        result = runner.invoke(cli.app, args, input=stdin)
        assert result.exit_code == code, result.output
        assert "Check the shell and working directory" in " ".join(result.output.split())
        if stdin:
            assert "No command to copy or run." in result.output


def test_clarifying_a_follow_up_does_not_reset_its_budget(monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_basic_env(monkeypatch)
    initial = CommandSuggestion(command="pwd", explanation="Find directory", reads_only=True)
    follow = CommandSuggestion(command="ls", explanation="Show files", reads_only=True)
    clarification = CommandSuggestion(
        command=None,
        explanation="Which folder?",
        clarification="Which folder?",
        reads_only=True,
        revises_previous=True,
    )
    revision = CommandSuggestion(command="ls src", explanation="Show src", reads_only=True)
    proposals = iter([initial, clarification, revision])
    executed: list[str] = []
    structured: list[str] = []

    def run(command: str, **kwargs: object) -> ExecutionResult:
        executed.append(command)
        return ExecutionResult(returncode=0, stdout="ok", stderr="", combined_output="ok")

    def summarize(prompt: str, res: ExecutionResult, model: str) -> tuple[str, CommandSuggestion]:
        structured.append(prompt)
        return "Located directory.", follow

    monkeypatch.setattr(cli, "propose_command", lambda *a, **kw: next(proposals))
    monkeypatch.setattr(cli, "run_command", run)
    monkeypatch.setattr(cli, "summarize_interactive_output", summarize)
    monkeypatch.setattr(cli, "summarize_output", lambda *a, **kw: "Done.")
    result = runner.invoke(
        cli.app, ["-i"], input="find cwd and list files\nr\nchange the folder\nsrc\nr\nr\nexit\n"
    )
    assert result.exit_code == 0, result.output
    assert executed == ["pwd", "ls src"] and structured == ["find cwd and list files"]
    assert "No command to copy or run" in result.output


@pytest.mark.parametrize("fail_at", [1, 2, 3], ids=["start", "proposal", "review-recheck"])
def test_lost_cwd_cancels_session_without_traceback(
    monkeypatch: pytest.MonkeyPatch,
    fail_at: int,
) -> None:
    _patch_basic_env(monkeypatch)
    calls = 0

    def context() -> Context:
        nonlocal calls
        calls += 1
        if calls >= fail_at:
            raise FileNotFoundError("synthetic removed cwd")
        return _sample_ctx()

    monkeypatch.setattr(cli, "detect_context", context)
    monkeypatch.setattr(
        cli,
        "propose_command",
        lambda *a, **kw: CommandSuggestion(command="pwd", explanation="Show cwd", reads_only=True),
    )
    monkeypatch.setattr(cli, "run_command", lambda *a, **kw: pytest.fail("Missing cwd must stop"))
    result = runner.invoke(cli.app, ["-i"], input="where am i\nr\nexit\n")
    assert result.exit_code == 4 and isinstance(result.exception, SystemExit)
    assert "restart Sensei" in " ".join(result.output.split())
    assert "synthetic removed cwd" not in result.output
