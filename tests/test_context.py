"""Tests for environment context detection."""

from __future__ import annotations

import pytest

from shell_sensei.context import detect_context, detect_os, detect_shell, detect_tools


def test_detect_os_maps_darwin(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("platform.system", lambda: "Darwin")
    assert detect_os() == "macOS"


def test_detect_os_maps_linux(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("platform.system", lambda: "Linux")
    assert detect_os() == "Linux"


def test_detect_os_maps_windows(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("platform.system", lambda: "Windows")
    assert detect_os() == "Windows"


def test_detect_shell_posix(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SHELL", "/bin/zsh")
    assert detect_shell("macOS") == "zsh"


def test_detect_shell_windows_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("SHELL", raising=False)
    monkeypatch.setenv("COMSPEC", r"C:\Windows\System32\cmd.exe")
    monkeypatch.delenv("PSEXECUTIONPOLICYPREFERENCE", raising=False)
    monkeypatch.delenv("POWERSHELL_DISTRIBUTION_CHANNEL", raising=False)
    assert detect_shell("Windows") == "cmd"


def test_detect_tools_filters_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    available = {"git", "uv"}
    monkeypatch.setattr(
        "shutil.which", lambda name: f"/usr/bin/{name}" if name in available else None
    )
    assert detect_tools(("git", "docker", "uv")) == ["git", "uv"]


def test_detect_context_returns_valid_model(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("platform.system", lambda: "Linux")
    monkeypatch.setenv("SHELL", "/usr/bin/bash")
    monkeypatch.setattr("os.getcwd", lambda: "/tmp/demo")
    monkeypatch.setattr("shutil.which", lambda name: "/usr/bin/git" if name == "git" else None)

    ctx = detect_context()
    assert ctx.os == "Linux"
    assert ctx.shell == "bash"
    assert ctx.cwd == "/tmp/demo"
    assert ctx.tools == ["git"]
