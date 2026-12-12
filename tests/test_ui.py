"""Tests for Rich UI helpers and the SHELL-SENSEI startup banner."""

from __future__ import annotations

import io

from rich.console import Console

from shell_sensei.models import CommandSuggestion, Verdict
from shell_sensei.ui import (
    ASCII_FALLBACK_BANNER,
    BANNER_LINES,
    print_answer,
    print_banner,
    print_clarification,
    print_command_plan,
    print_error,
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
