"""CLI entry point and workflow orchestration for shell-sensei."""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Any

import typer
from pydantic import ValidationError
from typer.core import TyperCommand, TyperGroup

from shell_sensei import __version__
from shell_sensei.clipboard import copy_command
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
from shell_sensei.llm import (
    LLMError,
    contains_secret,
    propose_command,
    summarize_interactive_output,
    summarize_output,
)
from shell_sensei.models import (
    AppConfig,
    ClarificationContext,
    CommandSuggestion,
    Context,
    ExecutionResult,
    Verdict,
    classify_no_command,
)
from shell_sensei.recipes import (
    RecipeError,
    RecipeSaveBlocked,
    load_recipes,
    preview_recipe,
    preview_recipe_save,
    save_recipe,
)
from shell_sensei.safety import classify
from shell_sensei.ui import (
    confirm_copy,
    confirm_execution,
    confirm_recipe_save,
    format_recipe_value,
    print_answer,
    print_banner,
    print_clarification,
    print_command_plan,
    print_error,
    print_interactive_actions,
    print_interactive_plan,
    print_recipe_preview,
    read_interactive_input,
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


def _context_or_exit() -> Context:
    """A removed or inaccessible working directory cannot anchor a reviewed command."""
    try:
        return detect_context()
    except OSError as exc:
        print_error(
            "Working directory unavailable. Change to an existing directory and restart Sensei."
        )
        raise typer.Exit(code=4) from exc


def _maybe_echo_key_hint(model: str, shell: str | None = None) -> None:
    """Print an env-var export template when a known provider has no key set in the environment."""
    expected_envs = api_key_envs_for_model(model)
    if expected_envs and not any(os.environ.get(var, "").strip() for var in expected_envs):
        target_shell = shell if shell is not None else _context_or_exit().shell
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
    env_ctx: Context = _context_or_exit()

    try:
        suggestion = propose_command(prompt, env_ctx, model)
    except LLMError as exc:
        print_error(str(exc))
        _maybe_echo_key_hint(model, env_ctx.shell)
        return 1

    if suggestion.command is None or not suggestion.command.strip():
        message = suggestion.clarification or suggestion.explanation
        if not _interactive_text_ok(message):
            print_error("Model response withheld; please restate your request.")
            return 1
        print_clarification(message)
        return 0

    if "\n" in suggestion.command or "\r" in suggestion.command:
        print_error("Refusing multi-line command proposed by the model.")
        return 1
    if not suggestion.command.isprintable() or contains_secret(suggestion.command):
        print_error("Nonprintable or credential-bearing command withheld; nothing executed.")
        return 1
    if suggestion.clarification:
        print_error("Conflicting proposal and clarification. Please restate your request.")
        return 1
    command = suggestion.command.strip()
    verdict = _escalate_if_mutating(classify(command, env_ctx), suggestion.reads_only)
    if verdict.level == "blocked":
        reasons = "; ".join(verdict.reasons) if verdict.reasons else "blocked by safety gate"
        print_error(f"Refusing to run blocked command ({reasons}).")
        return 2

    print_command_plan(_displayable_suggestion(suggestion), verdict, show_explain=explain)
    if verdict.touches_sensitive_data:
        typer.echo(
            "Note: this command may touch sensitive paths, so its output will "
            "not be sent to the LLM for summarization (raw output only)."
        )

    if dry_run:
        typer.echo("Dry-run: command not executed.")
        return 0

    if verdict.level == "caution" and not yes and not confirm_execution(command):
        typer.echo("Cancelled; command not executed.")
        return 3

    code, _ = _execute_reviewed(command, env_ctx, verdict, prompt, model, raw=raw)
    return code


def _execute_reviewed(
    command: str,
    env_ctx: Context,
    verdict: Verdict,
    user_request: str,
    model: str,
    *,
    raw: bool,
    allow_follow_up: bool = False,
) -> tuple[int, CommandSuggestion | None]:
    """Run exactly the reviewed command. A suggested next action is data, never execution."""
    try:
        result = run_command(command, shell=env_ctx.shell, cwd=env_ctx.cwd, stream=True)
    except OSError:
        print_error(
            "Could not run the command locally. Check the shell and working directory; not retried."
        )
        return 4, None
    if result.interrupted or result.timed_out:
        print_error(_format_execution_failure(result))
        return (3 if result.interrupted else 4), None

    follow_up = None
    if not (raw or verdict.touches_sensitive_data):
        try:
            if result.truncated:
                summary = None
            elif allow_follow_up and result.returncode == 0:
                summary, follow_up = summarize_interactive_output(user_request, result, model)
            else:
                summary = summarize_output(user_request, result, model)
        except LLMError as exc:
            print_error(f"Could not summarize output: {exc}")
        else:
            if summary is None:
                typer.echo("Summary skipped because the output capture is incomplete.", err=True)
                follow_up = None
            elif contains_secret(summary):
                print_error("Summary withheld because it may contain credentials.")
                follow_up = None
            else:
                print_answer(summary)

    if result.returncode != 0:
        print_error(_format_execution_failure(result))
        return 4, None

    return 0, follow_up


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


@dataclass
class _Candidate:
    suggestion: CommandSuggestion
    context: Context
    user_task: list[str]
    allow_follow_up: bool


@dataclass
class _PendingClarification:
    """Keep the review budget local; send only clarification fields to the provider."""

    context: ClarificationContext
    allow_follow_up: bool


def _interactive_verdict(suggestion: CommandSuggestion, ctx: Context) -> Verdict | None:
    """Fail closed before displaying or exporting an untrusted candidate."""
    command = suggestion.command or ""
    if not command.strip() or not command.isprintable():
        print_error("Invalid candidate: expected a printable single-line command.")
        return None
    verdict = _escalate_if_mutating(classify(command, ctx), suggestion.reads_only)
    if verdict.level == "blocked":
        print_error("Safety: blocked. Command withheld; nothing copied or run.")
        return None
    credential_bearing = contains_secret(command)
    if verdict.touches_sensitive_data or credential_bearing:
        print_error("Sensitive or credential-bearing command withheld; nothing copied or run.")
        if credential_bearing:
            typer.echo(
                "Try asking for a command that reads the credential locally from an "
                "environment variable. Set its value outside Sensei."
            )
        return None
    return verdict


def _interactive_text_ok(text: str) -> bool:
    """Do not print model-authored control characters or detectable credentials."""
    return bool(text) and text.isprintable() and not contains_secret(text)


def _displayable_suggestion(suggestion: CommandSuggestion) -> CommandSuggestion:
    """Preserve the reviewed shell command; do not render secrets in model-authored annotations."""
    return suggestion.model_copy(
        update={
            "command": (suggestion.command or "").strip(),
            "explanation": (
                suggestion.explanation
                if _interactive_text_ok(suggestion.explanation)
                else "Review the command before using it."
            ),
            "flag_breakdown": [
                text for text in (suggestion.flag_breakdown or []) if _interactive_text_ok(text)
            ],
        }
    )


def _interactive_proposal(
    line: str,
    model: str,
    *,
    pending: _PendingClarification | None,
    active: _Candidate | None,
    explain: bool,
    dry_run: bool,
) -> tuple[_Candidate | None, _PendingClarification | None]:
    """Generate a fresh proposal; the previous candidate is never an action fallback."""
    ctx = _context_or_exit()
    if contains_secret(line):
        print_error("Request contains possible credentials. Remove them and try again.")
        return None, None
    try:
        if pending is not None:
            suggestion = propose_command(line, ctx, model, prior_clarification=pending.context)
        elif active is not None:
            suggestion = propose_command(line, ctx, model, active_user_task=active.user_task)
        else:
            suggestion = propose_command(line, ctx, model)
    except LLMError as exc:
        message = str(exc)
        print_error(message if _interactive_text_ok(message) else "Model request failed.")
        _maybe_echo_key_hint(model, ctx.shell)
        return None, None

    user_task = [line]
    allow_follow_up = True
    if active is not None:
        if suggestion.revises_previous is True:
            user_task = [*active.user_task, line]
            allow_follow_up = active.allow_follow_up
        elif suggestion.revises_previous is not False:
            print_clarification("Is that a correction or a new task? Please restate the full task.")
            return None, None
    elif pending is not None:
        user_task = [pending.context.original_request, *pending.context.answers, line]
        allow_follow_up = pending.allow_follow_up

    if suggestion.command is None or not suggestion.command.strip():
        question = suggestion.clarification or suggestion.explanation
        if not _interactive_text_ok(question):
            print_error("Model response withheld; please restate your request.")
            return None, None
        print_clarification(question)
        if classify_no_command(suggestion) == "clarification":
            return None, _PendingClarification(
                context=ClarificationContext(
                    original_request=user_task[0], answers=user_task[1:], question=question
                ),
                allow_follow_up=allow_follow_up,
            )
        return None, None

    return _present_candidate(
        suggestion,
        ctx,
        user_task,
        explain=explain,
        dry_run=dry_run,
        allow_follow_up=allow_follow_up,
    ), None


def _present_candidate(
    suggestion: CommandSuggestion,
    ctx: Context,
    user_task: list[str],
    *,
    explain: bool,
    dry_run: bool,
    allow_follow_up: bool,
    from_summary: bool = False,
) -> _Candidate | None:
    """Both initial and follow-up proposals use the same admission and review flow."""
    if suggestion.clarification:
        print_error("Conflicting proposal and clarification. Please restate your request.")
        return None
    verdict = _interactive_verdict(suggestion, ctx)
    if verdict is None:
        return None

    if from_summary:
        if verdict.level != "safe" or not suggestion.reads_only:
            typer.echo("No follow-up offered. Describe the next step yourself to review it.")
            return None
        typer.echo("Next step for this request (not run):")
    suggestion = _displayable_suggestion(suggestion)
    print_interactive_plan(suggestion, verdict, show_explain=explain)
    print_interactive_actions(dry_run=dry_run)
    return _Candidate(suggestion, ctx, user_task, allow_follow_up)


def _act_on_candidate(
    action: str, candidate: _Candidate, model: str, *, dry_run: bool, raw: bool, explain: bool
) -> _Candidate | None:
    """Consume an explicit action, recheck the exact displayed candidate, and never retry it."""
    if action == "run" and dry_run:
        typer.echo("Dry-run: command not executed.")
        return None
    ctx = _context_or_exit()
    if ctx != candidate.context:
        print_error("Shell context changed. Please request the command again.")
        return None
    verdict = _interactive_verdict(candidate.suggestion, ctx)
    if verdict is None:
        return None
    command = candidate.suggestion.command or ""
    if verdict.level == "caution":
        approval = confirm_copy if action == "copy" else confirm_execution
        if not approval(command):
            typer.echo("Cancelled; command not copied or executed.")
            return None
    if action == "copy":
        if copy_command(command):
            typer.echo("Copied to clipboard.")
        else:
            typer.echo("Clipboard unavailable. Copy the reviewed command manually:")
            typer.echo(command, color=False)
        return None
    _, follow_up = _execute_reviewed(
        command,
        ctx,
        verdict,
        " | ".join(candidate.user_task),
        model,
        raw=raw,
        allow_follow_up=candidate.allow_follow_up,
    )
    if follow_up is None or (follow_up.command or "").strip() == command:
        return None
    return _present_candidate(
        follow_up,
        ctx,
        candidate.user_task,
        explain=explain,
        dry_run=False,
        allow_follow_up=False,
        from_summary=True,
    )


def _run_interactive_workflow(
    *,
    dry_run: bool,
    yes: bool,
    raw: bool,
    explain: bool,
    model: str | None,
) -> None:
    """Review, refine, copy or run one active task without automatic execution."""
    resolved_model = _start_session(model)
    ctx = _context_or_exit()
    typer.echo(f"Interactive mode: {ctx.os} / {ctx.shell}")
    typer.echo("Describe what you need. Nothing runs until you choose Run. Type 'exit' to leave.")
    if yes:
        typer.echo(
            "Note: --yes applies only to a single one-shot request; here each "
            "caution command will ask for confirmation."
        )

    pending: _PendingClarification | None = None
    active: _Candidate | None = None
    actions = {"c": "copy", "copy": "copy", "r": "run", "run": "run"}
    while True:
        try:
            raw_line = read_interactive_input(
                active=active is not None, pending=pending is not None
            )
        except (EOFError, KeyboardInterrupt):
            typer.echo()
            break

        line = raw_line.strip()
        if not line:
            continue
        choice = line.lower()
        if choice in ("exit", "quit"):
            break
        if choice == "cancel" or (pending is None and choice in ("skip", "s")):
            if pending is not None:
                typer.echo("Pending clarification cancelled.")
            else:
                typer.echo("Skipped; no command copied or run.")
            pending = None
            active = None
            continue
        if pending is None and choice in ("y", "yes", "n", "no"):
            typer.echo(
                "No confirmation is pending. "
                + (
                    "Choose Copy, Run or Skip first."
                    if active is not None
                    else "Describe a new task."
                )
            )
            continue
        if pending is None and choice in actions:
            if active is None:
                typer.echo("No command to copy or run. Describe what you need first.")
            else:
                active = _act_on_candidate(
                    actions[choice],
                    active,
                    resolved_model,
                    dry_run=dry_run,
                    raw=raw,
                    explain=explain,
                )
            continue

        active, pending = _interactive_proposal(
            line,
            resolved_model,
            pending=pending,
            active=active,
            explain=explain,
            dry_run=dry_run,
        )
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
        help="Skip one-shot caution confirmation (interactive actions still ask).",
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
        help="Start an interactive command review session (copy, run, skip, or refine).",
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
                typer.echo(key_setup_hint(hint_model, _context_or_exit().shell))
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
        preview = preview_recipe(name, file, _context_or_exit())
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
        preview = preview_recipe_save(name, command, file, _context_or_exit())
    except RecipeSaveBlocked as exc:
        print_error(str(exc))
        raise typer.Exit(code=2) from exc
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
