"""CLI entry point and workflow orchestration for shell-sensei."""

from __future__ import annotations

import os
from typing import Any

import typer
from pydantic import ValidationError
from typer.core import TyperGroup

from shell_sensei import __version__
from shell_sensei.config import ConfigError, config_path, ensure_config, load_config, save_config
from shell_sensei.context import detect_context
from shell_sensei.doctor import (
    api_key_envs_for_model,
    format_report,
    key_setup_hint,
    run_doctor,
)
from shell_sensei.executor import run_command
from shell_sensei.llm import LLMError, propose_command, summarize_output
from shell_sensei.models import AppConfig, Context, Verdict
from shell_sensei.safety import classify
from shell_sensei.ui import (
    confirm_execution,
    print_answer,
    print_banner,
    print_clarification,
    print_command_plan,
    print_error,
)


class _PromptOrSubcommandGroup(TyperGroup):
    """Route known subcommands normally and pass remaining positional args as prompt words."""

    def parse_args(self, ctx: Any, args: list[str]) -> list[str]:
        rest = super().parse_args(ctx, args)
        if ctx._protected_args:
            cmd_name = ctx._protected_args[0]
            if self.get_command(ctx, cmd_name) is None:
                ctx.args = [*ctx._protected_args, *ctx.args]
                ctx._protected_args = []
        return rest


app = typer.Typer(
    name="shell-sensei",
    cls=_PromptOrSubcommandGroup,
    invoke_without_command=True,
    help="Turn plain-English questions into safe, reviewed shell commands.",
    no_args_is_help=True,
    subcommand_metavar="[PROMPT]... | COMMAND [ARGS]...",
    add_completion=False,
)


def _version_callback(value: bool) -> None:
    if value:
        typer.echo(f"shell-sensei {__version__}")
        raise typer.Exit()


def _maybe_echo_key_hint(model: str, shell: str) -> None:
    """Print an env-var export template when a known provider has no key set in the environment."""
    expected_envs = api_key_envs_for_model(model)
    if expected_envs and not any(os.environ.get(var, "").strip() for var in expected_envs):
        typer.echo(key_setup_hint(model, shell))


def _escalate_if_mutating(verdict: Verdict, reads_only: bool) -> Verdict:
    """Escalate 'safe' verdicts to 'caution' when the model reports side effects."""
    if verdict.level == "safe" and not reads_only:
        return Verdict(
            level="caution",
            reasons=[
                *verdict.reasons,
                "Model reports this command changes state (reads_only=False)",
            ],
        )
    return verdict


def _resolve_model(model_opt: str | None, default_model: str) -> str:
    """Return a validated model override or fall back to the configured default."""
    if model_opt is None:
        return default_model
    resolved = model_opt.strip()
    if not resolved:
        print_error("Model name must not be empty.")
        raise typer.Exit(code=1)
    return resolved


def _start_session(model_opt: str | None) -> str:
    """Load config, resolve the active model, and print the startup banner once."""
    try:
        cfg = ensure_config()
    except ConfigError as exc:
        print_error(str(exc))
        raise typer.Exit(code=1) from exc

    resolved_model = _resolve_model(model_opt, cfg.model)
    print_banner()
    return resolved_model


def _process_prompt(
    prompt: str,
    *,
    model: str,
    dry_run: bool,
    yes: bool,
    raw: bool,
    explain: bool,
) -> int:
    """Process one prompt through proposal, safety gate, execution, and summary."""
    env_ctx: Context = detect_context()

    try:
        suggestion = propose_command(prompt, env_ctx, model)
    except LLMError as exc:
        print_error(str(exc))
        _maybe_echo_key_hint(model, env_ctx.shell)
        return 1

    if suggestion.command is None or not suggestion.command.strip():
        print_clarification(suggestion.clarification or suggestion.explanation)
        return 0

    command = suggestion.command
    verdict = _escalate_if_mutating(classify(command, env_ctx), suggestion.reads_only)
    print_command_plan(suggestion, verdict, show_explain=explain)

    if verdict.level == "blocked":
        reasons = "; ".join(verdict.reasons) if verdict.reasons else "blocked by safety gate"
        print_error(f"Refusing to run blocked command ({reasons}).")
        return 2

    if dry_run:
        typer.echo("Dry-run: command not executed.")
        return 0

    if verdict.level == "caution" and not yes and not confirm_execution(command):
        typer.echo("Cancelled; command not executed.")
        return 3

    result = run_command(command, shell=env_ctx.shell, cwd=env_ctx.cwd, stream=True)
    if result.interrupted:
        typer.echo("Command interrupted.", err=True)
        return 3

    if not raw:
        try:
            summary = summarize_output(prompt, result, model)
        except LLMError as exc:
            print_error(f"Could not summarize output: {exc}")
        else:
            print_answer(summary)

    if result.timed_out or result.returncode != 0:
        if result.timed_out:
            print_error("Command timed out.")
        return 4

    return 0


def _run_prompt_workflow(
    prompt: str,
    *,
    dry_run: bool,
    yes: bool,
    raw: bool,
    explain: bool,
    model: str | None,
) -> None:
    """Orchestrate one-shot config loading, model resolution, banner, and prompt execution."""
    resolved_model = _start_session(model)
    code = _process_prompt(
        prompt,
        model=resolved_model,
        dry_run=dry_run,
        yes=yes,
        raw=raw,
        explain=explain,
    )
    raise typer.Exit(code=code)


def _run_interactive_workflow(
    *,
    dry_run: bool,
    yes: bool,
    raw: bool,
    explain: bool,
    model: str | None,
) -> None:
    """Run an interactive prompt loop sharing session options across requests."""
    resolved_model = _start_session(model)
    typer.echo("Interactive mode: type 'exit' or 'quit' (or press Ctrl-D/Ctrl-C) to leave.")

    while True:
        try:
            raw_line = input("sensei> ")
        except (EOFError, KeyboardInterrupt):
            typer.echo()
            break

        line = raw_line.strip()
        if not line:
            continue
        if line.lower() in ("exit", "quit"):
            break

        _process_prompt(
            line,
            model=resolved_model,
            dry_run=dry_run,
            yes=yes,
            raw=raw,
            explain=explain,
        )


def _save_validated_model(value: str) -> None:
    """Validate a model via AppConfig, persist it, and display env-var setup instructions."""
    try:
        validated = AppConfig(model=value)
    except ValidationError as exc:
        msg = exc.errors()[0]["msg"] if exc.errors() else "invalid model"
        print_error(f"Invalid model: {msg}")
        raise typer.Exit(code=1) from exc

    try:
        saved_path = save_config(validated) or config_path()
    except ConfigError as exc:
        print_error(str(exc))
        raise typer.Exit(code=1) from exc

    typer.echo(f"Saved model '{validated.model}' to {saved_path}")
    typer.echo(key_setup_hint(validated.model, detect_context().shell))
    typer.echo("Test your setup with: sensei doctor")


@app.callback()
def main_callback(
    typer_ctx: typer.Context,
    dry_run: bool = typer.Option(
        False,
        "--dry-run",
        "-n",
        help="Propose and safety-check a command without executing it.",
    ),
    yes: bool = typer.Option(
        False,
        "--yes",
        "-y",
        help="Skip confirmation for caution commands (blocked commands still refuse).",
    ),
    raw: bool = typer.Option(
        False,
        "--raw",
        help="Stream live command output without calling the LLM to summarize it.",
    ),
    explain: bool = typer.Option(
        False,
        "--explain",
        help="Show per-flag breakdown for the proposed command.",
    ),
    model: str | None = typer.Option(
        None,
        "--model",
        "-m",
        help="Override the configured provider/model for this request.",
    ),
    interactive: bool = typer.Option(
        False,
        "--interactive",
        "-i",
        help="Start an interactive prompt loop (banner once, exit/quit to leave).",
    ),
    version: bool = typer.Option(
        False,
        "--version",
        "-V",
        help="Show the application version and exit.",
        callback=_version_callback,
        is_eager=True,
    ),
) -> None:
    """Root CLI callback."""
    if typer_ctx.invoked_subcommand is not None:
        return

    prompt_words = typer_ctx.args
    if interactive and prompt_words:
        print_error("Use either a prompt or --interactive, not both.")
        raise typer.Exit(code=1)

    if interactive:
        _run_interactive_workflow(
            dry_run=dry_run,
            yes=yes,
            raw=raw,
            explain=explain,
            model=model,
        )
        return

    prompt = " ".join(prompt_words).strip()
    if not prompt:
        print_error("Please provide a prompt or subcommand (run --help for usage).")
        raise typer.Exit(code=1)

    _run_prompt_workflow(
        prompt,
        dry_run=dry_run,
        yes=yes,
        raw=raw,
        explain=explain,
        model=model,
    )


@app.command()
def doctor() -> None:
    """Verify configuration, provider API key env var, model reachability, and tools."""
    report = run_doctor()
    typer.echo(format_report(report))
    if report.config is not None:
        api_key_check = next((check for check in report.checks if check.name == "api_key"), None)
        if api_key_check is not None and api_key_check.status != "ok":
            typer.echo(key_setup_hint(report.config.model, detect_context().shell))
    raise typer.Exit(code=0 if report.ok else 1)


@app.command()
def config(
    model: str | None = typer.Option(
        None,
        "--model",
        "-m",
        help="Set the default provider/model in config (never stores API keys).",
    ),
    show: bool = typer.Option(
        False,
        "--show",
        help="Show the current config path, configured model, and API key setup hint.",
    ),
) -> None:
    """View or configure the default LLM model (API keys stay in environment variables)."""
    if show and model is not None:
        print_error("Use either --show or --model, not both.")
        raise typer.Exit(code=1)

    if show:
        try:
            current = load_config()
        except ConfigError as exc:
            print_error(str(exc))
            raise typer.Exit(code=1) from exc
        typer.echo(f"Config path: {config_path()}")
        typer.echo(f"Model: {current.model}")
        typer.echo(key_setup_hint(current.model, detect_context().shell))
        typer.echo("Test your setup with: sensei doctor")
        raise typer.Exit(code=0)

    if model is not None:
        _save_validated_model(model)
        raise typer.Exit(code=0)

    try:
        current = load_config()
    except ConfigError as exc:
        print_error(str(exc))
        raise typer.Exit(code=1) from exc

    typer.echo(f"Current config ({config_path()}): model={current.model}")
    value = str(
        typer.prompt(
            "Model (provider/model, e.g. gemini/gemini-3.5-flash-lite or openai/gpt-4o-mini)",
            default=current.model,
        )
    )
    _save_validated_model(value)
    raise typer.Exit(code=0)


def main() -> None:
    """Console script entry point."""
    app()


if __name__ == "__main__":
    main()
