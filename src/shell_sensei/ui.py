"""Rich terminal UI helpers and ANSI startup banner for shell-sensei."""

from __future__ import annotations

import os
import re
import sys
from pathlib import Path
from typing import TYPE_CHECKING

from rich.console import Console
from rich.text import Text

from shell_sensei import __version__
from shell_sensei.models import CommandSuggestion, Verdict

if TYPE_CHECKING:
    from prompt_toolkit.application import Application
    from prompt_toolkit.input import Input
    from prompt_toolkit.output import Output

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
    if target.width < len(BANNER_LINES[0]):
        # Do not fold a 92-column logo across a narrow editor pane.
        target.print(Text(f"Shell Sensei  v{__version__}", style="bold cyan"))
        return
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
    value = _visible_text(value)
    value_part: str | tuple[str, str] = (value, value_style) if value_style else value
    line = Text.assemble("  ", (f"{label:<10}", label_style), value_part)
    target.print(line, highlight=False)


def _print_bullet(console: Console | None, item: str) -> None:
    """Print an indented dim bullet item using Text spans so brackets stay literal."""
    target = console or _default_console
    line = Text.assemble("              ", (f"• {_visible_text(item)}", "dim"))
    target.print(line, highlight=False)


def print_command_plan(
    suggestion: CommandSuggestion,
    verdict: Verdict,
    show_explain: bool = False,
    console: Console | None = None,
    *,
    standalone: bool = False,
) -> None:
    """Display the proposed command, explanation, safety verdict, and optional flag breakdown."""
    target = console or _default_console
    safety_style = _SAFETY_STYLES.get(verdict.level, "bold white")

    if standalone:
        # Already checked as printable; write literally, not through wrapping/markup.
        print(suggestion.command or "", file=target.file, flush=True)
    else:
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


def _input_placeholder(*, active: bool, pending: bool) -> str:
    if pending:
        return "Answer the question or type cancel..."
    if active:
        return "Choose an action or describe a correction..."
    return "Describe what you want to do..."


def _has_editable_terminal() -> bool:
    """Keep redirected, dumb and simulated terminals on the regular input path."""
    return sys.stdin.isatty() and sys.stdout.isatty() and os.environ.get("TERM") != "dumb"


def read_interactive_input(*, active: bool = False, pending: bool = False) -> str:
    """Read the actual input inside a compact frame, never a decorative prompt."""
    if not _has_editable_terminal():
        return input("sensei> ")
    # Import lazily so one-shot commands do not pay terminal editor startup costs.
    title = "Review" if active else ("Clarify" if pending else "Ask Sensei")
    entry = _build_input_app(
        _input_placeholder(active=active, pending=pending), title=title, compact=active
    ).run()
    # The one-line editor scrolls horizontally while typing. Keep the *whole*
    # request in scrollback after Enter, rather than the last visible fragment.
    if entry.strip() and not (
        active and entry.strip().lower() in {"c", "copy", "r", "run", "s", "skip"}
    ):
        from shell_sensei.llm import contains_secret

        display = "[input hidden]" if contains_secret(entry) else _visible_text(entry)
        _default_console.print(Text.assemble(("You  ", "dim"), display))
    return entry


def _build_input_app(
    placeholder: str,
    *,
    title: str = "Ask Sensei",
    compact: bool = False,
    input_stream: Input | None = None,
    output_stream: Output | None = None,
) -> Application[str]:
    """Build an inline editor with a real cursor, placeholder, and mouse focus."""
    from prompt_toolkit.application import Application
    from prompt_toolkit.filters import Condition
    from prompt_toolkit.key_binding import KeyBindings
    from prompt_toolkit.key_binding.key_processor import KeyPressEvent
    from prompt_toolkit.layout import HorizontalAlign, HSplit, Layout, VSplit, Window
    from prompt_toolkit.layout.dimension import Dimension
    from prompt_toolkit.layout.processors import AfterInput, ConditionalProcessor
    from prompt_toolkit.output import ColorDepth
    from prompt_toolkit.styles import Style
    from prompt_toolkit.widgets import Label, TextArea

    field = TextArea(
        multiline=False,
        height=1,
        wrap_lines=False,
        focus_on_click=True,
        input_processors=[
            ConditionalProcessor(
                AfterInput([("class:placeholder", placeholder)]),
                filter=Condition(lambda: not field.text),
            )
        ],
    )
    bindings = KeyBindings()

    @bindings.add("enter")
    def submit(event: KeyPressEvent) -> None:
        event.app.exit(result=field.text)

    @bindings.add("c-c")
    def interrupt(event: KeyPressEvent) -> None:
        event.app.exit(exception=KeyboardInterrupt())

    @bindings.add("c-d", filter=Condition(lambda: not field.text))
    def eof(event: KeyPressEvent) -> None:
        event.app.exit(exception=EOFError())

    unicode_ok = _supports_unicode_blocks(Console())
    tl, tr, bl, br, horizontal, vertical = (
        ("╭", "╮", "╰", "╯", "─", "│") if unicode_ok else ("+", "+", "+", "+", "-", "|")
    )

    def edge(char: str, *, width: int | None = None) -> Window:
        return Window(char=char, width=width, height=1, style="class:frame")

    frame = HSplit(
        [
            VSplit(
                [
                    edge(tl, width=1),
                    edge(horizontal, width=1),
                    Label(f" {title} ", style="class:title", dont_extend_width=True),
                    edge(horizontal),
                    edge(tr, width=1),
                ],
                height=1,
            ),
            VSplit(
                [
                    edge(vertical, width=1),
                    edge(" ", width=1),
                    field,
                    edge(" ", width=1),
                    edge(vertical, width=1),
                ],
                height=1,
            ),
            VSplit([edge(bl, width=1), edge(horizontal), edge(br, width=1)], height=1),
        ],
        width=Dimension(preferred=78, max=78),
        height=3,
    )
    compact_row = VSplit(
        [
            Label(
                f"{title} > ",
                style="class:title",
                dont_extend_width=True,
            ),
            field,
        ],
        width=Dimension(preferred=78, max=78),
        height=1,
    )
    editor = VSplit([compact_row if compact else frame], align=HorizontalAlign.LEFT)
    style = Style.from_dict(
        {"frame": "ansicyan", "title": "ansicyan bold", "placeholder": "ansibrightblack"}
    )
    return Application(
        layout=Layout(editor, focused_element=field),
        key_bindings=bindings,
        # Mouse reporting intercepts trackpad scrolling in VS Code and other
        # terminals. Leave it off at a fresh/empty prompt so scrollback works.
        # A nonempty editing buffer can still receive click-to-position events.
        mouse_support=Condition(lambda: bool(field.text)),
        full_screen=False,
        erase_when_done=True,
        style=style,
        color_depth=ColorDepth.DEPTH_1_BIT if "NO_COLOR" in os.environ else None,
        input=input_stream,
        output=output_stream,
    )


def _visible_text(value: str) -> str:
    """Preserve prose line breaks, but show terminal controls as literal escapes."""
    if value.isprintable():
        return value
    return "".join(
        char if char == "\n" or char.isprintable() else ascii(char)[1:-1] for char in value
    )


def _answer_text(value: str) -> Text:
    """Style only inline code and strong emphasis; all other model text is literal."""
    text = _visible_text(value)
    rendered = Text()
    start = 0
    for match in re.finditer(r"`([^`\n]+)`|\*\*([^*\n]+)\*\*", text):
        rendered.append(text[start : match.start()])
        if match[1] is not None:
            rendered.append(match[1], style="bold cyan")
        else:
            rendered.append(match[2], style="bold")
        start = match.end()
    rendered.append(text[start:])
    return rendered


def _review_reasons(reasons: list[str]) -> str:
    """Group repeated classifier boilerplate, without dropping distinct risk details."""
    details: list[str] = []
    unknown: list[str] = []
    for reason in dict.fromkeys(reasons):
        match = re.fullmatch(r"Command '([^'\n]+)' is not on the safe allowlist", reason)
        if match:
            unknown.append(match[1])
        else:
            details.append(reason)
    if unknown:
        details.append("Not on the safe list: " + ", ".join(unknown))
    return "; ".join(details)


def _print_exact_command(target: Console, command: str) -> None:
    # no_wrap alone still crops segments to the console width. Disable cropping
    # and let the actual terminal soft-wrap, keeping the selectable text exact.
    target.print(Text(_visible_text(command), style="bold bright_cyan"), soft_wrap=True, crop=False)


def print_interactive_plan(
    suggestion: CommandSuggestion,
    verdict: Verdict,
    *,
    show_explain: bool = False,
    console: Console | None = None,
) -> None:
    """Emphasize the exact command while leaving explanations and verdict legible."""
    target = console or _default_console
    if not target.is_terminal:
        print_command_plan(suggestion, verdict, show_explain, target, standalone=True)
        return

    target.print()
    target.print(Text("Proposed command", style="dim"), highlight=False)
    _print_exact_command(target, suggestion.command or "")
    target.print()

    # Align wrapped explanation/safety text with its value, not the left edge.
    from rich.table import Table

    details = Table.grid(padding=(0, 1))
    details.add_column(no_wrap=True, style="dim")
    details.add_column()
    details.add_row("why", _answer_text(suggestion.explanation))
    details.add_row("safety", Text(verdict.level, style=_SAFETY_STYLES.get(verdict.level, "bold")))
    if verdict.level != "safe" and verdict.reasons:
        details.add_row("reason", Text(_visible_text(_review_reasons(verdict.reasons))))
    target.print(details)
    if show_explain and suggestion.flag_breakdown:
        _print_field(target, "flags", "", "dim")
        for item in suggestion.flag_breakdown:
            _print_bullet(target, item)
    target.print()


def print_interactive_actions(*, dry_run: bool = False, console: Console | None = None) -> None:
    """Highlight selectable actions without making Run the default."""
    # Actions belong to stdout, matching the existing interactive CLI.
    target = console or Console()
    if dry_run:
        target.print("Dry-run: command not executed.", style="dim")
    actions = Text.assemble(("Copy [c]", "bold cyan"))
    if not dry_run:
        actions.append("   ")
        actions.append("Run [r]", style="bold green")
    actions.append("   ")
    actions.append("Skip [s]", style="bold")
    hint = "Or type a correction"
    if target.width >= actions.cell_len + 3 + len(hint):
        actions.append(f"   {hint}", style="dim")
        target.print(actions)
    else:
        target.print(actions)
        target.print(Text(hint, style="dim"))


def print_answer(summary: str, console: Console | None = None) -> None:
    """Print the plain-English answer produced from command output."""
    target = console or _default_console
    target.print()
    target.print(Text("Answer", style="bold green"))
    target.print(_answer_text(summary))


def print_clarification(question: str, console: Console | None = None) -> None:
    """Print a clarification question when no command could be generated safely."""
    _print_field(console, "clarify", question, "bold yellow")


def print_error(message: str, console: Console | None = None) -> None:
    """Print a short error message."""
    _print_field(console, "error", message, "bold red")


def format_recipe_value(value: str) -> str:
    """Keep ordinary printable text exact; use repr for nonprintable or edge-whitespace text."""
    if value != value.strip() or any(not ch.isprintable() for ch in value):
        return repr(value)
    return value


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
    _print_field(output, "command", repr(command), "bold cyan")
    _print_field(output, "safety", verdict.level, "bold cyan", value_style=safety_style)
    _print_field(output, "reason", format_recipe_value(reasons), "bold cyan", value_style="dim")


def _confirm(prompt: str, *, title: str, command: str | None = None) -> bool:
    """Require fresh input for an approval; Enter, EOF and interrupt all decline."""
    try:
        if not _has_editable_terminal():
            return input(prompt).strip().lower() in ("y", "yes")

        # input() can report EOF on an idle nonblocking terminal. Use the
        # event-driven editor for both sides of the action/approval boundary.
        from prompt_toolkit.input.typeahead import clear_typeahead

        app = _build_input_app("Type y to approve, Enter to cancel...", title=title, compact=True)
        clear_typeahead(app.input)
        if sys.platform != "win32":
            import termios

            # Do not accept a queued second line from before this question.
            try:
                termios.tcflush(app.input.fileno(), termios.TCIFLUSH)
            except (OSError, termios.error):
                print_error("Terminal input unavailable; confirmation declined.")
                return False
        if command is None:
            print(prompt.rstrip(), flush=True)
        else:
            target = Console()
            target.print(Text("Confirm this exact command:", style="dim"))
            _print_exact_command(target, command)
        while True:
            answer = app.run().strip().lower()
            if answer in ("y", "yes"):
                return True
            if answer in ("", "n", "no", "cancel"):
                return False
            print("Please enter y or n.", flush=True)
            app.current_buffer.reset()
            clear_typeahead(app.input)
    except (EOFError, KeyboardInterrupt):
        return False


def confirm_recipe_save(target: Path) -> bool:
    """Require explicit confirmation for every recipe save, returning False on EOF/interrupt."""
    return _confirm(
        f"  Save recipe to {format_recipe_value(str(target))}? [y/N]: ", title="Confirm Save"
    )


def confirm_copy(command: str) -> bool:
    """Require explicit confirmation before exporting a cautious command."""
    return _confirm(
        f"  Copy cautious command `{command}`? [y/N]: ", title="Confirm Copy", command=command
    )


def confirm_execution(command: str) -> bool:
    """Prompt the user for explicit confirmation before running a CAUTION command."""
    return _confirm(
        f"  Run cautious command `{command}`? [y/N]: ", title="Confirm Run", command=command
    )
