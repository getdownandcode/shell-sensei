"""Tests for Rich UI helpers and the SHELL-SENSEI startup banner."""

from __future__ import annotations

import io
from pathlib import Path

import pytest
from rich.console import Console

from shell_sensei.models import CommandSuggestion, Verdict
from shell_sensei.ui import (
    ASCII_FALLBACK_BANNER,
    BANNER_LINES,
    confirm_recipe_save,
    format_recipe_value,
    print_answer,
    print_banner,
    print_clarification,
    print_command_plan,
    print_error,
    print_recipe_preview,
)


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
