"""CLI entry point and workflow orchestration for shell-sensei."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Annotated, Any

import typer
from pydantic import ValidationError
from typer.core import TyperCommand, TyperGroup

from shell_sensei import __version__
from shell_sensei.config import (
    AUTO_DETECT_ENV_VARS,
    ConfigError,
    config_path,
    load_config,
    resolve_model,
    save_config,
)
from shell_sensei.context import detect_context
from shell_sensei.doctor import (
    api_key_envs_for_model,
    format_report,
    key_setup_hint,
    run_doctor,
)
from shell_sensei.executor import run_command
from shell_sensei.llm import LLMError, propose_command, summarize_output
from shell_sensei.models import (
    AppConfig,
    ClarificationContext,
    Context,
    ExecutionResult,
    Verdict,
    classify_no_command,
)
from shell_sensei.recipes import (
    RecipeError,
    RecipeSaveRefused,
    load_recipes,
    preview_recipe,
    preview_recipe_save,
    save_recipe,
)
from shell_sensei.safety import classify
from shell_sensei.ui import (
    confirm_execution,
    confirm_recipe_save,
    format_recipe_value,
    print_answer,
    print_banner,
    print_clarification,
    print_command_plan,
    print_error,
    print_recipe_preview,
)

_PROMPT_WORDS = "shell_sensei.prompt_words"
_BARE_INVOCATION = "shell_sensei.bare_invocation"
_PROMPT_COMMAND = TyperCommand(name="prompt")


class _PromptOrSubcommandGroup(TyperGroup):
    """Route prompts after Typer has consumed the root options."""

    def parse_args(self, ctx: Any, args: list[str]) -> list[str]:
        if not args and not getattr(ctx, "resilient_parsing", False):
            ctx.meta[_BARE_INVOCATION] = True
        return super().parse_args(ctx, args)

    def resolve_command(self, ctx: Any, args: list[str]) -> tuple[str | None, Any, list[str]]:
        if self.get_command(ctx, args[0]) is not None:
            return super().resolve_command(ctx, args)

        # The group needs a command to dispatch. The root callback owns the prompt
        # workflow, so give it the words and return an unregistered placeholder.
        ctx.meta[_PROMPT_WORDS] = args
        return "prompt", _PROMPT_COMMAND, []


app = typer.Typer(
    name="shell-sensei",
    cls=_PromptOrSubcommandGroup,
    invoke_without_command=True,
    help="Turn plain-English questions into safe, reviewed shell commands.",
    no_args_is_help=False,
    subcommand_metavar="[PROMPT]... | COMMAND [ARGS]...",
    add_completion=False,
)
recipes_app = typer.Typer(
    name="recipes",
    help="List, preview, and save local TOML recipes without executing them.",
    no_args_is_help=True,
)
app.add_typer(recipes_app, name="recipes")


def _is_interactive_terminal() -> bool:
    """Return True only when both stdin and stdout are open terminals."""
    for stream in (sys.stdin, sys.stdout):
        if stream is None or getattr(stream, "closed", False):
            return False
        isatty = getattr(stream, "isatty", None)
        if not callable(isatty):
            return False
        try:
            if not isatty():
                return False
        except (OSError, ValueError):
            return False
    return True


def _version_callback(value: bool) -> None:
    if value:
        typer.echo(f"shell-sensei {__version__}")
        raise typer.Exit()


def _maybe_echo_key_hint(model: str, shell: str | None = None) -> None:
    """Print an env-var export template when a known provider has no key set in the environment."""
    expected_envs = api_key_envs_for_model(model)
    if expected_envs and not any(os.environ.get(var, "").strip() for var in expected_envs):
        target_shell = shell if shell is not None else detect_context().shell
        typer.echo(key_setup_hint(model, target_shell))


def _escalate_if_mutating(verdict: Verdict, reads_only: bool) -> Verdict:
    """Escalate 'safe' verdicts to 'caution' when the model reports side effects."""
    if verdict.level == "safe" and not reads_only:
        return Verdict(
            level="caution",
            reasons=[
                *verdict.reasons,
                "Model reports this command changes state (reads_only=False)",
            ],
            touches_sensitive_data=verdict.touches_sensitive_data,
        )
    return verdict


def _no_model_message() -> str:
    """Explain how to select a model when flag, config, and env detection all miss."""
    return (
        "No model configured and no provider API key found in the environment.\n"
        f"Set one of {', '.join(AUTO_DETECT_ENV_VARS)} in your shell, "
        "or save a model with: sensei config --model <provider/model>\n"
        "Then verify with: sensei doctor"
    )


def _load_config_or_exit() -> AppConfig:
    """Load the saved config, reporting any config error and exiting with code 1."""
    try:
        return load_config(config_path())
    except ConfigError as exc:
        print_error(str(exc))
        raise typer.Exit(code=1) from exc


def _start_session(model_opt: str | None) -> str:
    """Load config, resolve the active model, and print the startup banner once."""
    cfg = _load_config_or_exit()

    try:
        resolved = resolve_model(model_opt, cfg)
    except ValueError as exc:
        print_error(str(exc) + ".")
        raise typer.Exit(code=1) from exc
    if resolved is None:
        print_error(_no_model_message())
        raise typer.Exit(code=1)

    print_banner()
    return resolved.model


def _format_execution_failure(result: ExecutionResult) -> str:
    """Describe interruption, timeout, or nonzero exit locally with accurate guidance."""
    if result.interrupted:
        return (
            f"Command interrupted (exit status {result.returncode}). "
            "Execution stopped before completion; partial side effects may have occurred, "
            "and it was not retried. Check local state before running it again."
        )
    if result.timed_out:
        return (
            f"Command timed out (exit status {result.returncode}). "
            "Partial side effects may have occurred, and the command was not retried. "
            "Output was not sent for summary; check local state and review the output above "
            "before trying again."
        )
    return (
        f"Command exited with status {result.returncode}. "
        "Review the output above before adjusting the request; it was not retried."
    )


def _format_user_request(prompt: str, pending: ClarificationContext | None) -> str:
    """Build user-authored request text for summarization without model-authored questions."""
    if pending is None:
        return prompt
    parts = [pending.original_request, *pending.answers, prompt]
    return " | ".join(part for part in parts if part)


def _process_prompt(
    prompt: str,
    *,
    model: str,
    dry_run: bool,
    yes: bool,
    raw: bool,
    explain: bool,
    pending: ClarificationContext | None = None,
) -> tuple[int, ClarificationContext | None]:
    """Process one prompt through proposal, safety gate, execution, and summary."""
    env_ctx: Context = detect_context()

    try:
        if pending is None:
            suggestion = propose_command(prompt, env_ctx, model)
        else:
            suggestion = propose_command(prompt, env_ctx, model, prior_clarification=pending)
    except LLMError as exc:
        print_error(str(exc))
        _maybe_echo_key_hint(model, env_ctx.shell)
        return 1, None

    if suggestion.command is None or not suggestion.command.strip():
        print_clarification(suggestion.clarification or suggestion.explanation)
        if classify_no_command(suggestion) == "clarification":
            question = (suggestion.clarification or "").strip()
            if pending is None:
                next_pending = ClarificationContext(original_request=prompt, question=question)
            else:
                next_pending = ClarificationContext(
                    original_request=pending.original_request,
                    answers=[*pending.answers, prompt],
                    question=question,
                )
            return 0, next_pending
        return 0, None

    command = suggestion.command.strip()
    if "\n" in command or "\r" in command:
        print_error("Refusing multi-line command proposed by the model.")
        return 1, None
    verdict = _escalate_if_mutating(classify(command, env_ctx), suggestion.reads_only)
    print_command_plan(suggestion, verdict, show_explain=explain)

    if verdict.level == "blocked":
        reasons = "; ".join(verdict.reasons) if verdict.reasons else "blocked by safety gate"
        print_error(f"Refusing to run blocked command ({reasons}).")
        return 2, None

    if verdict.touches_sensitive_data:
        typer.echo(
            "Note: this command may touch sensitive paths, so its output will "
            "not be sent to the LLM for summarization (raw output only)."
        )

    if dry_run:
        typer.echo("Dry-run: command not executed.")
        return 0, None

    if verdict.level == "caution" and not yes and not confirm_execution(command):
        typer.echo("Cancelled; command not executed.")
        return 3, None

    result = run_command(command, shell=env_ctx.shell, cwd=env_ctx.cwd, stream=True)
    if result.interrupted:
        print_error(_format_execution_failure(result))
        return 3, None

    if result.timed_out:
        print_error(_format_execution_failure(result))
        return 4, None

    if not (raw or verdict.touches_sensitive_data):
        try:
            summary = summarize_output(_format_user_request(prompt, pending), result, model)
        except LLMError as exc:
            print_error(f"Could not summarize output: {exc}")
        else:
            if summary is None:
                typer.echo("Summary skipped because the output capture is incomplete.", err=True)
            else:
                print_answer(summary)

    if result.returncode != 0:
        print_error(_format_execution_failure(result))
        return 4, None

    return 0, None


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
    code, _ = _process_prompt(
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
    """Run an interactive prompt loop sharing session options across requests.

    ``--yes`` is deliberately not carried across requests: it approves one
    request only, so every caution command in the loop asks again. Only a
    single pending clarifying question is held in memory for the next reply.
    """
    resolved_model = _start_session(model)
    typer.echo("Interactive mode: type 'exit' or 'quit' (or press Ctrl-D/Ctrl-C) to leave.")
    if yes:
        typer.echo(
            "Note: --yes applies only to a single one-shot request; here each "
            "caution command will ask for confirmation."
        )

    pending: ClarificationContext | None = None
    while True:
        try:
            raw_line = input("sensei> ")
        except (EOFError, KeyboardInterrupt):
            pending = None
            typer.echo()
            break

        line = raw_line.strip()
        if not line:
            continue
        if line.lower() in ("exit", "quit"):
            pending = None
            break
        if pending is not None and line.lower() == "cancel":
            pending = None
            typer.echo("Pending clarification cancelled.")
            continue

        prior_pending = pending
        pending = None
        try:
            _code, pending = _process_prompt(
                line,
                model=resolved_model,
                dry_run=dry_run,
                yes=False,
                raw=raw,
                explain=explain,
                pending=prior_pending,
            )
        finally:
            prior_pending = None
        if pending is not None:
            typer.echo("Reply to answer, or type 'cancel' to clear it.")


def _save_validated_model(value: str) -> None:
    """Validate a model via AppConfig, persist it, and display env-var setup instructions."""
    try:
        validated = AppConfig(model=value)
    except ValidationError as exc:
        msg = exc.errors()[0]["msg"] if exc.errors() else "invalid model"
        print_error(f"Invalid model: {msg}")
        raise typer.Exit(code=1) from exc

    try:
        saved_path = save_config(validated)
    except ConfigError as exc:
        print_error(str(exc))
        raise typer.Exit(code=1) from exc

    assert validated.model is not None
    typer.echo(f"Saved model '{validated.model}' to {saved_path}")
    _maybe_echo_key_hint(validated.model)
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
        help=(
            "Override model selection (--model > saved config > env auto-detect) for this request."
        ),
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
    prompt_words = typer_ctx.meta.get(_PROMPT_WORDS)
    if prompt_words is None and typer_ctx.invoked_subcommand is not None:
        return

    if interactive and prompt_words:
        print_error("Use either a prompt or --interactive, not both.")
        raise typer.Exit(code=1)

    if typer_ctx.meta.get(_BARE_INVOCATION):
        if _is_interactive_terminal():
            _run_interactive_workflow(
                dry_run=dry_run,
                yes=yes,
                raw=raw,
                explain=explain,
                model=model,
            )
            return
        typer.echo(typer_ctx.get_help())
        raise typer.Exit(code=0)

    if interactive:
        _run_interactive_workflow(
            dry_run=dry_run,
            yes=yes,
            raw=raw,
            explain=explain,
            model=model,
        )
        return

    prompt = " ".join(prompt_words or ()).strip()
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
            hint_model = report.model or report.config.model
            if hint_model is not None:
                typer.echo(key_setup_hint(hint_model, detect_context().shell))
            else:
                typer.echo(
                    "Set one of "
                    f"{', '.join(AUTO_DETECT_ENV_VARS)}, "
                    "or run: sensei config --model <provider/model>"
                )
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
        current = _load_config_or_exit()
        typer.echo(f"Config path: {config_path()}")
        typer.echo(f"Model: {current.model or '(none saved - auto-detects from env vars)'}")
        resolved = resolve_model(config=current)
        if resolved is not None:
            typer.echo(f"Active model: {resolved.model} (source: {resolved.source})")
            _maybe_echo_key_hint(resolved.model)
        else:
            typer.echo(
                "No provider API key env var found. Set one of "
                f"{', '.join(AUTO_DETECT_ENV_VARS)}, or run: sensei config --model <provider/model>"
            )
        typer.echo("Test your setup with: sensei doctor")
        raise typer.Exit(code=0)

    if model is not None:
        _save_validated_model(model)
        raise typer.Exit(code=0)

    current = _load_config_or_exit()
    typer.echo(f"Current config ({config_path()}): model={current.model or '(none saved)'}")
    value = str(
        typer.prompt(
            "Model (provider/model, e.g. gemini/gemini-2.5-flash or openai/gpt-4o-mini)",
            default=current.model,
        )
    )
    _save_validated_model(value)
    raise typer.Exit(code=0)


@recipes_app.command("list")
def recipes_list(
    file: Annotated[
        Path,
        typer.Option("--file", help="Path to a local TOML recipe file."),
    ],
) -> None:
    """List literal recipe names from an explicit local TOML file."""
    try:
        recipes = load_recipes(file)
    except RecipeError as exc:
        print_error(str(exc))
        raise typer.Exit(code=1) from exc

    if not recipes:
        typer.echo(f"No recipes found in '{file}'.", err=True)
        raise typer.Exit(code=0)

    for name in sorted(recipes):
        typer.echo(name)


@recipes_app.command("preview")
def recipes_preview(
    name: Annotated[
        str,
        typer.Argument(help="Literal recipe name from the [recipes] table."),
    ],
    file: Annotated[
        Path,
        typer.Option("--file", help="Path to a local TOML recipe file."),
    ],
) -> None:
    """Preview one literal recipe command with its safety verdict and reasons."""
    try:
        preview = preview_recipe(name, file, detect_context())
    except RecipeError as exc:
        print_error(str(exc))
        raise typer.Exit(code=1) from exc

    print_recipe_preview(preview.name, preview.command, preview.verdict)
    if preview.verdict.level == "blocked":
        reasons = (
            "; ".join(preview.verdict.reasons)
            if preview.verdict.reasons
            else "blocked by safety gate"
        )
        print_error(f"Refusing blocked recipe command ({reasons}).")
        raise typer.Exit(code=2)


@recipes_app.command("save")
def recipes_save(
    name: Annotated[
        str,
        typer.Argument(help="Literal recipe name to save under [recipes]."),
    ],
    command: Annotated[
        str,
        typer.Argument(help="Literal single-line command to save without executing it."),
    ],
    file: Annotated[
        Path,
        typer.Option("--file", help="Path to a local TOML recipe file."),
    ],
) -> None:
    """Preview and explicitly confirm saving one literal recipe to a local TOML file."""
    try:
        preview = preview_recipe_save(name, command, file, detect_context())
    except RecipeSaveRefused as exc:
        print_error(str(exc))
        raise typer.Exit(code=exc.exit_code) from exc
    except RecipeError as exc:
        print_error(str(exc))
        raise typer.Exit(code=1) from exc

    print_recipe_preview(preview.name, preview.command, preview.verdict, target=preview.path)
    if not confirm_recipe_save(preview.path):
        typer.echo("Cancelled; recipe not saved.")
        raise typer.Exit(code=3)

    try:
        save_recipe(preview)
    except RecipeError as exc:
        print_error(str(exc))
        raise typer.Exit(code=1) from exc

    typer.echo(f"Saved recipe to '{format_recipe_value(str(preview.path))}'.")


def main() -> None:
    """Console script entry point."""
    app()


if __name__ == "__main__":
    main()
