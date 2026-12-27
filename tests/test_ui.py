"""Tests for Rich UI helpers and the SHELL-SENSEI startup banner."""

from __future__ import annotations

import io
import re
import subprocess
import sys
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from functools import partial
from pathlib import Path

import pytest
from rich.console import Console

from shell_sensei.models import CommandSuggestion, Verdict
from shell_sensei.ui import (
    ASCII_FALLBACK_BANNER,
    BANNER_LINES,
    _build_input_app,
    _input_placeholder,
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
from tests.pty_helpers import read_until as read_pty_until


def test_banner_lines_have_expected_shape() -> None:
    assert len(BANNER_LINES) == 6
    widths = {len(line) for line in BANNER_LINES}
    assert len(widths) == 1


def test_print_banner_renders_unicode_logo_on_utf8() -> None:
    buf = io.StringIO()
    console = Console(file=buf, force_terminal=False, color_system=None, width=120)
    print_banner(console=console)
    output = buf.getvalue()
    assert "███████╗" in output
    assert "shell-sensei" in output


def test_print_banner_falls_back_to_ascii_when_encoding_narrow() -> None:
    raw_bytes = io.BytesIO()
    wrapper = io.TextIOWrapper(raw_bytes, encoding="cp1252", errors="strict")
    console = Console(file=wrapper, force_terminal=False, color_system=None, width=120)
    print_banner(console=console)
    wrapper.flush()
    rendered = raw_bytes.getvalue().decode("cp1252").replace("\r\n", "\n")
    assert ASCII_FALLBACK_BANNER in rendered


def test_print_command_plan_displays_command_why_safety_and_flags() -> None:
    buf = io.StringIO()
    console = Console(file=buf, force_terminal=False, color_system=None, width=120)
    suggestion = CommandSuggestion(
        command="docker system df",
        explanation="Shows disk usage for images, containers, and volumes.",
        reads_only=True,
        flag_breakdown=["system df: display docker disk usage"],
    )
    verdict = Verdict(level="safe", reasons=["Read-only docker system df"])

    print_command_plan(suggestion, verdict, show_explain=True, console=console)
    output = buf.getvalue()
    assert "docker system df" in output
    assert "Shows disk usage" in output
    assert "safe" in output
    assert "system df: display docker disk usage" in output


def test_print_answer_clarification_and_error() -> None:
    buf = io.StringIO()
    console = Console(file=buf, force_terminal=False, color_system=None, width=120)
    print_answer("14 images using 6.2 GB.", console=console)
    print_clarification("Which port do you want to inspect?", console=console)
    print_error("Missing GEMINI_API_KEY.", console=console)

    output = buf.getvalue()
    assert "14 images using 6.2 GB." in output
    assert "Which port do you want to inspect?" in output
    assert "Missing GEMINI_API_KEY." in output


def test_print_command_plan_preserves_bracket_character_classes() -> None:
    buf = io.StringIO()
    console = Console(file=buf, force_terminal=False, color_system=None, width=120)
    suggestion = CommandSuggestion(
        command="grep '[a-z]' app.log",
        explanation="Search for lowercase [a-z] characters.",
        reads_only=True,
        flag_breakdown=["'[a-z]': match lowercase ASCII letters"],
    )
    verdict = Verdict(level="safe", reasons=[])

    print_command_plan(suggestion, verdict, show_explain=True, console=console)
    output = buf.getvalue()
    assert "grep '[a-z]' app.log" in output
    assert "Search for lowercase [a-z] characters." in output
    assert "'[a-z]': match lowercase ASCII letters" in output


def test_ui_helpers_preserve_closing_markup_tags_without_markup_error() -> None:
    buf = io.StringIO()
    console = Console(file=buf, force_terminal=False, color_system=None, width=120)
    suggestion = CommandSuggestion(
        command="ls [/tmp]",
        explanation="List [/bold] directory literally.",
        reads_only=True,
        flag_breakdown=["[/tmp]: path argument with [/bold]"],
    )
    verdict = Verdict(level="caution", reasons=["Uses [/tmp] and [/bold]"])

    print_command_plan(suggestion, verdict, show_explain=True, console=console)
    print_answer("Found [/tmp] and [/bold].", console=console)
    print_clarification("Did you mean [/tmp] or [/bold]?", console=console)
    print_error("Failed on [/tmp] with [/bold].", console=console)

    output = buf.getvalue()
    assert "ls [/tmp]" in output
    assert "List [/bold] directory literally." in output
    assert "Uses [/tmp] and [/bold]" in output
    assert "[/tmp]: path argument with [/bold]" in output
    assert "Found [/tmp] and [/bold]." in output
    assert "Did you mean [/tmp] or [/bold]?" in output
    assert "Failed on [/tmp] with [/bold]." in output


def test_ui_helpers_do_not_inject_ansi_or_links_on_truecolor_console() -> None:
    buf = io.StringIO()
    console = Console(file=buf, force_terminal=True, color_system="truecolor", width=120)
    spoof = "[red]spoofed[/red]"
    evil_link = "[link=https://evil.example]click[/link]"
    payload = f"{spoof} {evil_link}"

    suggestion = CommandSuggestion(
        command=f"echo '{spoof}'",
        explanation=f"Why {payload}",
        reads_only=False,
        flag_breakdown=[payload],
    )
    verdict = Verdict(level="caution", reasons=[f"Reason {payload}"])

    print_command_plan(suggestion, verdict, show_explain=True, console=console)
    print_answer(f"Ans {payload}", console=console)
    print_clarification(f"Ask {payload}", console=console)
    print_error(f"Err {payload}", console=console)

    output = buf.getvalue()
    assert f"echo '{spoof}'" in output
    assert f"Why {payload}" in output
    assert f"Reason {payload}" in output
    assert f"• {payload}" in output
    assert f"Ans {payload}" in output
    assert f"Ask {payload}" in output
    assert f"Err {payload}" in output
    assert "\x1b[31m" not in output
    assert "\x1b]8;" not in output


def test_print_command_plan_preserves_exact_layout_and_alignment() -> None:
    buf = io.StringIO()
    console = Console(file=buf, force_terminal=False, color_system=None, width=120)
    suggestion = CommandSuggestion(
        command="rm -rf /tmp/demo",
        explanation="Deletes demo directory.",
        reads_only=False,
        flag_breakdown=["-rf: recursive force"],
    )
    verdict = Verdict(level="blocked", reasons=["Dangerous recursive delete"])

    print_command_plan(suggestion, verdict, show_explain=True, console=console)

    assert buf.getvalue() == (
        "  command   rm -rf /tmp/demo\n"
        "  why       Deletes demo directory.\n"
        "  safety    blocked\n"
        "  reason    Dangerous recursive delete\n"
        "  flags     \n"
        "              • -rf: recursive force\n"
        "\n"
    )


def test_format_recipe_value_preserves_normal_printable_text() -> None:
    assert format_recipe_value("git status -s") == "git status -s"
    assert format_recipe_value("/tmp/recipes.toml") == "/tmp/recipes.toml"
    assert format_recipe_value(r"C:\Users\dev\recipes.toml") == r"C:\Users\dev\recipes.toml"
    assert format_recipe_value('echo "café" \\ ok') == 'echo "café" \\ ok'


def test_format_recipe_value_uses_repr_for_nonprintable_and_edge_whitespace() -> None:
    assert format_recipe_value("  echo\thi\x1b[31m\n") == repr("  echo\thi\x1b[31m\n")
    assert format_recipe_value("hi ") == repr("hi ")
    assert format_recipe_value("a\\b\x1b") == repr("a\\b\x1b")


def test_print_recipe_preview_uses_repr_for_command_and_optional_target() -> None:
    buf = io.StringIO()
    console = Console(file=buf, force_terminal=False, color_system=None, width=120)
    verdict = Verdict(level="caution", reasons=["Touches sensitive path"])

    print_recipe_preview("recipe", "echo hi\t\x1b[31m", verdict, console, target=" lead.toml ")

    output = buf.getvalue()
    assert repr("echo hi\t\x1b[31m") in output
    assert repr(" lead.toml ") in output
    assert "Touches sensitive path" in output
    assert "\x1b" not in output


def test_print_recipe_preview_distinguishes_literal_backslash_from_tab() -> None:
    verdict = Verdict(level="caution", reasons=["Check command"])
    outputs: list[str] = []
    for command in (r"echo \t", "echo \t"):
        buf = io.StringIO()
        console = Console(file=buf, force_terminal=False, color_system=None, width=120)
        print_recipe_preview("recipe", command, verdict, console)
        outputs.append(buf.getvalue())

    assert repr(r"echo \t") in outputs[0]
    assert repr("echo \t") in outputs[1]
    assert outputs[0] != outputs[1]


def test_confirm_recipe_save_uses_repr_for_target_prompt(monkeypatch: pytest.MonkeyPatch) -> None:
    prompts: list[str] = []

    def fake_input(prompt: str) -> str:
        prompts.append(prompt)
        return "n"

    monkeypatch.setattr("builtins.input", fake_input)

    assert confirm_recipe_save(Path(" lead.toml ")) is False
    assert repr(" lead.toml ") in prompts[0]


@pytest.mark.parametrize("width", [38, 100])
def test_interactive_presentation_preserves_literal_command_and_order(width: int) -> None:
    buf = io.StringIO()
    console = Console(file=buf, force_terminal=True, color_system=None, width=width)
    command = "grep '[a-z]' app.log"
    suggestion = CommandSuggestion(
        command=command, explanation="Find lowercase letters.", reads_only=True
    )
    print_interactive_plan(suggestion, Verdict(level="safe", reasons=[]), console=console)
    print_interactive_actions(console=console)
    output = buf.getvalue()
    assert command in output.splitlines()
    assert output.index(command) < output.index("why") < output.index("safety")
    assert "Copy [c]" in output and "Run [r]" in output and "Skip [s]" in output
    assert "Or type a correction" in output


@pytest.mark.parametrize("width", [24, 38, 92, 120])
def test_long_colored_command_is_exact_on_one_logical_line(width: int) -> None:
    buf = io.StringIO()
    console = Console(file=buf, force_terminal=True, color_system="truecolor", width=width)
    command = "printf '%s' '" + "pkg[one]  " * 15 + "SENTINEL_END'"
    print_interactive_plan(
        CommandSuggestion(command=command, explanation="Print text.", reads_only=True),
        Verdict(level="caution", reasons=[]),
        console=console,
    )
    output = re.sub(r"\x1b\[[0-9;]*m", "", buf.getvalue())
    assert output.splitlines().count(command) == 1


def test_review_groups_only_repeated_generic_risks() -> None:
    buf = io.StringIO()
    console = Console(file=buf, force_terminal=True, color_system=None, width=100)
    reasons = [
        "Contains command substitution",
        "Command 'if' is not on the safe allowlist",
        "Command 'then' is not on the safe allowlist",
        "Command 'if' is not on the safe allowlist",
        "May write to disk",
    ]
    print_interactive_plan(
        CommandSuggestion(command="example", explanation="Review.", reads_only=False),
        Verdict(level="caution", reasons=reasons),
        console=console,
    )
    output = buf.getvalue()
    assert "Contains command substitution" in output and "May write to disk" in output
    assert "Not on the safe list: if, then" in " ".join(output.split())
    assert "allowlist" not in output


def test_summary_formats_inline_emphasis_but_not_links_or_terminal_controls() -> None:
    buf = io.StringIO()
    console = Console(file=buf, force_terminal=True, color_system="truecolor", width=120)
    print_answer("Use **uv**. Run `uv pip list`. [red] [link=x] \x1b]8; `unterminated", console)
    rendered = buf.getvalue()
    assert "Use uv. Run uv pip list. [red] [link=x] \\x1b]8; `unterminated" in re.sub(
        r"\x1b\[[0-9;]*m", "", rendered
    )
    assert "\x1b]8;" not in rendered


def test_narrow_banner_uses_single_line_wordmark() -> None:
    buf = io.StringIO()
    print_banner(Console(file=buf, force_terminal=True, color_system=None, width=36))
    assert len(buf.getvalue().splitlines()) == 1
    assert "Shell Sensei" in buf.getvalue() and "█" not in buf.getvalue()


def test_interactive_dry_run_hides_run_action() -> None:
    buf = io.StringIO()
    console = Console(file=buf, force_terminal=True, color_system=None, width=80)
    print_interactive_actions(dry_run=True, console=console)
    assert "Dry-run: command not executed." in buf.getvalue()
    assert "Run [r]" not in buf.getvalue()


def test_redirected_input_uses_plain_prompt(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("shell_sensei.ui._has_editable_terminal", lambda: False)
    monkeypatch.setattr(
        "builtins.input", lambda prompt: "list files" if prompt == "sensei> " else ""
    )
    assert read_interactive_input() == "list files"


def test_submitted_prompt_does_not_repeat_sensitive_text_in_scrollback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from types import SimpleNamespace

    entry = "inspect API_KEY=fictional_test_value"
    rendered = io.StringIO()
    monkeypatch.setattr("shell_sensei.ui._has_editable_terminal", lambda: True)
    monkeypatch.setattr(
        "shell_sensei.ui._build_input_app", lambda *a, **kw: SimpleNamespace(run=lambda: entry)
    )
    monkeypatch.setattr("shell_sensei.ui._default_console", Console(file=rendered))
    assert read_interactive_input() == entry
    assert (
        "[input hidden]" in rendered.getvalue()
        and "fictional_test_value" not in rendered.getvalue()
    )


def test_contextual_placeholder() -> None:
    assert _input_placeholder(active=False, pending=False) == "Describe what you want to do..."
    assert (
        _input_placeholder(active=True, pending=False)
        == "Choose an action or describe a correction..."
    )
    assert _input_placeholder(active=False, pending=True) == "Answer the question or type cancel..."


def test_real_input_edits_and_submits() -> None:
    from prompt_toolkit.input import create_pipe_input
    from prompt_toolkit.output import DummyOutput

    with create_pipe_input() as pipe:
        app = _build_input_app(
            "Describe what you want to do...", input_stream=pipe, output_stream=DummyOutput()
        )
        # Type a typo, move left, delete it, insert the right character, then submit.
        pipe.send_text("gti status")
        pipe.send_bytes(b"\x01\x1b[C\x1b[3~\x1b[Ct\r")
        assert app.run() == "git status"


@pytest.mark.parametrize(("key", "error"), [(b"\x03", KeyboardInterrupt), (b"\x04", EOFError)])
def test_real_input_exit_keys(key: bytes, error: type[BaseException]) -> None:
    from prompt_toolkit.input import create_pipe_input
    from prompt_toolkit.output import DummyOutput

    with create_pipe_input() as pipe:
        app = _build_input_app("Ask anything...", input_stream=pipe, output_stream=DummyOutput())
        pipe.send_bytes(key)
        with pytest.raises(error):
            app.run()


@contextmanager
def _colored_terminal(
    program: str, *, width: int = 100
) -> Iterator[tuple[subprocess.Popen[bytes], int, Callable[[bytes], bytes]]]:
    if sys.platform == "win32":
        pytest.skip("POSIX pseudo-terminal")

    import fcntl
    import os
    import pty
    import struct
    import termios

    master, slave = pty.openpty()
    fcntl.ioctl(slave, termios.TIOCSWINSZ, struct.pack("HHHH", 24, width, 0, 0))
    # A terminal emulator assigns its PTY to the foreground session. Otherwise
    # macOS bash can acquire the unowned slave and hang it up on exit.
    program = "import fcntl, termios; fcntl.ioctl(0, termios.TIOCSCTTY, 0)\n" + program
    with subprocess.Popen(
        [sys.executable, "-u", "-c", program],
        start_new_session=True,
        stdin=slave,
        stdout=slave,
        stderr=slave,
        env={**os.environ, "TERM": "xterm-256color", "COLUMNS": str(width), "FORCE_COLOR": "1"},
    ) as proc:
        os.close(slave)

        try:
            yield proc, master, partial(read_pty_until, master)
        finally:
            if proc.poll() is None:
                proc.kill()
            os.close(master)


def test_closed_terminal_fails_without_spinning() -> None:
    with (
        _colored_terminal("print('child done')") as (_proc, _master, read_until),
        pytest.raises(EOFError, match="child done"),
    ):
        read_until(b"missing marker")


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX pseudo-terminal")
def test_continuously_readable_terminal_still_obeys_deadline(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import os

    from tests import pty_helpers

    reader, writer = os.pipe()
    try:
        os.write(writer, b"x")  # Remains readable because read_chunk is stubbed.
        ticks = iter((0.0, 0.2, 1.1))
        monkeypatch.setattr(pty_helpers, "monotonic", lambda: next(ticks))
        monkeypatch.setattr(pty_helpers, "read_chunk", lambda _fd: b"x")
        with pytest.raises(TimeoutError, match="missing marker"):
            read_pty_until(reader, b"missing marker", timeout=1)
    finally:
        os.close(reader)
        os.close(writer)


def test_colored_terminal_mouse_edit_inside_frame() -> None:
    import os

    program = (
        "from shell_sensei.ui import read_interactive_input; "
        "print('SUBMITTED:'+repr(read_interactive_input())); "
        "print('NEXT:'+repr(read_interactive_input(active=True)))"
    )
    with _colored_terminal(program) as (proc, master, read_until):
        initial = read_until(b"Describe what you want to do")
        assert b"Ask Sensei" in initial
        assert b"sensei>" not in initial
        # Mouse capture stays off until there is editable text. Native
        # two-finger scrollback belongs to the terminal at an idle prompt.
        assert b"\x1b[?1000h" not in initial
        assert b"\x1b[?1006h" not in initial
        os.write(master, b"gti status")
        editing = read_until(b"gti status")
        assert b"\x1b[?1000h" in editing
        assert b"\x1b[?1006h" in editing
        # Click immediately after the typo; backspace twice and replace it.
        os.write(master, b"\x1b[<0;6;2M\x1b[<0;6;2m\x7f\x7fit\r")
        # The next fresh input must release capture, including after
        # submitting an editable prompt. Scroll gestures are native again.
        submitted = read_until(b"Choose an action or describe a correction")
        assert b"SUBMITTED:'git status'" in submitted
        assert b"\x1b[?1000l" in submitted
        assert b"\x1b[?1006l" in submitted
        after_submit = submitted.split(b"SUBMITTED:'git status'", 1)[1]
        assert b"\x1b[?1000h" not in after_submit
        assert b"\x1b[?1006h" not in after_submit
        os.write(master, b"skip\r")
        assert b"NEXT:'skip'" in read_until(b"NEXT:'skip'")
        assert proc.wait(timeout=10) == 0


def test_narrow_cli_shows_full_command_before_and_during_fresh_approval(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Drive the actual bare CLI with a harmless real printf; only the model is offline."""
    import os

    # Exercise the CI/default shell, regardless of the developer's login shell.
    monkeypatch.setenv("SHELL", "/bin/bash")
    payload = "long-preview-" * 10 + "SENTINEL_END"
    command = f"printf %s {payload}"
    program = f"""
from shell_sensei import cli
from shell_sensei.models import AppConfig, CommandSuggestion
cli.load_config = lambda *a, **kw: AppConfig(model="openai/mock")
cli.propose_command = lambda *a, **kw: CommandSuggestion(
    command={command!r}, explanation="Print the test marker.", reads_only=True)
cli.summarize_output = lambda *a, **kw: "Observed **all** of the text."
cli.summarize_interactive_output = lambda *a, **kw: ("Observed **all** of the text.", None)
cli.main()
"""
    with _colored_terminal(program, width=48) as (proc, master, read_until):
        read_until(b"Describe what")
        os.write(master, b"print a marker\r")
        proposed = read_until(b"Choose an action")
        assert command.encode() in proposed
        os.write(master, b"r\r")
        approval = read_until(b"Type y to approve")
        assert command.encode() in approval
        assert b"Observed" not in approval
        os.write(master, b"y\r")
        result = read_until(b"Describe what")
        assert payload.encode() in result and b"Observed" in result and b"**" not in result
        os.write(master, b"exit\r")
        assert proc.wait(timeout=10) == 0


def test_confirmation_fails_closed_if_terminal_input_cannot_be_flushed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    if sys.platform == "win32":
        pytest.skip("POSIX terminal input flush")

    import termios

    from prompt_toolkit.input import create_pipe_input
    from prompt_toolkit.output import DummyOutput

    with create_pipe_input() as pipe:
        app = _build_input_app("Approve?", input_stream=pipe, output_stream=DummyOutput())
        monkeypatch.setattr("shell_sensei.ui._has_editable_terminal", lambda: True)
        monkeypatch.setattr("shell_sensei.ui._build_input_app", lambda *a, **kw: app)
        monkeypatch.setattr(app, "run", lambda: pytest.fail("Cannot safely ask for approval"))

        def unavailable(*args: object) -> None:
            raise termios.error(5, "Input/output error")

        monkeypatch.setattr(termios, "tcflush", unavailable)
        assert confirm_execution("python3 -m pip list") is False
