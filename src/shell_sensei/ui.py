"""Rich terminal UI helpers and ANSI startup banner for shell-sensei."""

from __future__ import annotations

import sys
from pathlib import Path

from rich.console import Console
from rich.text import Text

from shell_sensei import __version__
from shell_sensei.models import CommandSuggestion, Verdict

# ANSI Shadow logo matching the SHELL-SENSEI startup banner (6 rows x 92 columns).
BANNER_LINES: tuple[str, ...] = (
    "███████╗██╗  ██╗███████╗██╗     ██╗           ███████╗███████╗███╗   ██╗███████╗███████╗██╗",
    "██╔════╝██║  ██║██╔════╝██║     ██║           ██╔════╝██╔════╝████╗  ██║██╔════╝██╔════╝██║",
    "███████╗███████║█████╗  ██║     ██║     █████╗███████╗█████╗  ██╔██╗ ██║███████╗█████╗  ██║",
    "╚════██║██╔══██║██╔══╝  ██║     ██║     ╚════╝╚════██║██╔══╝  ██║╚██╗██║╚════██║██╔══╝  ██║",
    "███████║██║  ██║███████╗███████╗███████╗      ███████║███████╗██║ ╚████║███████║███████╗██║",
    "╚══════╝╚═╝  ╚═╝╚══════╝╚══════╝╚══════╝      ╚══════╝╚══════╝╚═╝  ╚═══╝╚══════╝╚══════╝╚═╝",
)

ASCII_FALLBACK_BANNER = (
    "  ____  _   _ _____ _     _       ____  _____ _   _ ____  _____ ___\n"
    " / ___|| | | | ____| |   | |     / ___|| ____| \\ | / ___|| ____|_ _|\n"
    " \\___ \\| |_| |  _| | |   | | ____\\___ \\|  _| |  \\| \\___ \\|  _|  | |\n"
    "  ___) |  _  | |___| |___| ||_____|__) | |___| |\\  |___) | |___ | |\n"
    " |____/|_| |_|_____|_____|_____| |____/|_____|_| \\_|____/|_____|___|"
)

_SAFETY_STYLES: dict[str, str] = {
    "safe": "bold green",
    "caution": "bold yellow",
    "blocked": "bold red",
}

_default_console = Console(stderr=True)


def _supports_unicode_blocks(console: Console) -> bool:
    encoding = console.encoding or getattr(sys.stdout, "encoding", None) or "utf-8"
    try:
        "█╔╗╚═║".encode(encoding)
    except (LookupError, UnicodeEncodeError):
        return False
    return True


def print_banner(console: Console | None = None) -> None:
    """Render the SHELL-SENSEI startup banner so users see the CLI has started."""
    target = console or _default_console
    if _supports_unicode_blocks(target):
        for idx, line in enumerate(BANNER_LINES):
            style = "bold cyan" if idx < 3 else "cyan"
            target.print(Text(line, style=style), highlight=False)
    else:
        target.print(Text(ASCII_FALLBACK_BANNER, style="bold cyan"), highlight=False)
    target.print(
        Text(f"  shell-sensei v{__version__} · natural-language shell assistant", style="dim"),
        highlight=False,
    )
    target.print()


def _print_field(
    console: Console | None,
    label: str,
    value: str,
    label_style: str,
    *,
    value_style: str | None = None,
) -> None:
    """Print a labeled UI line using Text spans so untrusted values cannot inject Rich markup."""
    target = console or _default_console
    value_part: str | tuple[str, str] = (value, value_style) if value_style else value
    line = Text.assemble("  ", (f"{label:<10}", label_style), value_part)
    target.print(line, highlight=False)


def _print_bullet(console: Console | None, item: str) -> None:
    """Print an indented dim bullet item using Text spans so brackets stay literal."""
    target = console or _default_console
    line = Text.assemble("              ", (f"• {item}", "dim"))
    target.print(line, highlight=False)


def print_command_plan(
    suggestion: CommandSuggestion,
    verdict: Verdict,
    show_explain: bool = False,
    console: Console | None = None,
) -> None:
    """Display the proposed command, explanation, safety verdict, and optional flag breakdown."""
    target = console or _default_console
    safety_style = _SAFETY_STYLES.get(verdict.level, "bold white")

    _print_field(target, "command", suggestion.command or "", "bold cyan")
    _print_field(target, "why", suggestion.explanation, "bold cyan")
    _print_field(target, "safety", verdict.level, "bold cyan", value_style=safety_style)

    if verdict.level != "safe" and verdict.reasons:
        _print_field(target, "reason", "; ".join(verdict.reasons), "bold cyan", value_style="dim")

    if show_explain and suggestion.flag_breakdown:
        _print_field(target, "flags", "", "bold cyan")
        for item in suggestion.flag_breakdown:
            _print_bullet(target, item)

    target.print()


def print_answer(summary: str, console: Console | None = None) -> None:
    """Print the plain-English answer produced from command output."""
    target = console or _default_console
    target.print()
    _print_field(target, "answer", summary, "bold green")


def print_clarification(question: str, console: Console | None = None) -> None:
    """Print a clarification question when no command could be generated safely."""
    _print_field(console, "clarify", question, "bold yellow")


def print_error(message: str, console: Console | None = None) -> None:
    """Print a short error message."""
    _print_field(console, "error", message, "bold red")


def format_recipe_value(value: str) -> str:
    """Escape nonprintable or edge-whitespace text for review while keeping normal text exact."""
    if not value:
        return value
    start = 0
    while start < len(value) and value[start].isspace():
        start += 1
    end = len(value)
    while end > start and value[end - 1].isspace():
        end -= 1
    needs_escape = start > 0 or end < len(value) or any(not ch.isprintable() for ch in value)
    if not needs_escape:
        return value

    simple = {
        "\\": "\\\\",
        "\n": "\\n",
        "\r": "\\r",
        "\t": "\\t",
        "\b": "\\b",
        "\f": "\\f",
        "\v": "\\v",
    }
    parts: list[str] = []
    for index, ch in enumerate(value):
        code = ord(ch)
        if ch in simple:
            parts.append(simple[ch])
        elif index < start or index >= end or not ch.isprintable():
            if code <= 0xFF:
                parts.append(f"\\x{code:02x}")
            elif code <= 0xFFFF:
                parts.append(f"\\u{code:04x}")
            else:
                parts.append(f"\\U{code:08x}")
        else:
            parts.append(ch)
    return "".join(parts)


def print_recipe_preview(
    name: str,
    command: str,
    verdict: Verdict,
    console: Console | None = None,
    *,
    target: Path | str | None = None,
) -> None:
    """Display literal recipe values, optional save target, verdict, and reasons safely."""
    output = console or _default_console
    safety_style = _SAFETY_STYLES.get(verdict.level, "bold white")
    reasons = "; ".join(verdict.reasons) if verdict.reasons else "none"

    if target is not None:
        _print_field(output, "target", format_recipe_value(str(target)), "bold cyan")
    _print_field(output, "recipe", format_recipe_value(name), "bold cyan")
    _print_field(output, "command", format_recipe_value(command), "bold cyan")
    _print_field(output, "safety", verdict.level, "bold cyan", value_style=safety_style)
    _print_field(output, "reason", format_recipe_value(reasons), "bold cyan", value_style="dim")


def confirm_recipe_save(target: Path) -> bool:
    """Require explicit confirmation for every recipe save, returning False on EOF/interrupt."""
    try:
        answer = input(f"  Save recipe to {format_recipe_value(str(target))}? [y/N]: ")
    except (EOFError, KeyboardInterrupt):
        return False
    return answer.strip().lower() in ("y", "yes")


def confirm_execution(command: str) -> bool:
    """Prompt the user for explicit confirmation before running a CAUTION command."""
    try:
        answer = input(f"  Run cautious command `{command}`? [y/N]: ")
    except (EOFError, KeyboardInterrupt):
        return False
    return answer.strip().lower() in ("y", "yes")
