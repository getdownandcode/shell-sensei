"""Clipboard transport receives literal text, never a shell program."""

from __future__ import annotations

import subprocess

import pytest

from shell_sensei import clipboard


def test_macos_clipboard_uses_fixed_argv_and_exact_bytes(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("shell_sensei.clipboard.sys.platform", "darwin")
    calls: list[tuple[list[str], dict[str, object]]] = []

    def fake_run(argv: list[str], **kwargs: object) -> None:
        calls.append((argv, kwargs))

    monkeypatch.setattr("shell_sensei.clipboard.subprocess.run", fake_run)
    command = "find 'my files' -type f -name '*.py'"
    assert clipboard.copy_command(command)
    assert calls == [
        (
            ["/usr/bin/pbcopy"],
            {
                "input": command.encode("utf-8"),
                "stdout": subprocess.DEVNULL,
                "stderr": subprocess.DEVNULL,
                "check": True,
                "timeout": 5,
            },
        )
    ]


def test_clipboard_failure_and_unsupported_os(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("shell_sensei.clipboard.sys.platform", "darwin")

    def unavailable(*args: object, **kwargs: object) -> None:
        raise FileNotFoundError

    monkeypatch.setattr("shell_sensei.clipboard.subprocess.run", unavailable)
    assert not clipboard.copy_command("pwd")
    monkeypatch.setattr("shell_sensei.clipboard.sys.platform", "linux")
    monkeypatch.setattr(
        "shell_sensei.clipboard.subprocess.run",
        lambda *a, **kw: pytest.fail("no clipboard on this OS"),
    )
    assert not clipboard.copy_command("pwd")
