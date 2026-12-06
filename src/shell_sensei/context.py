"""Deterministic detection of OS, shell, working directory, and installed tools."""

from __future__ import annotations

import os
import platform
import shutil
from collections.abc import Sequence

from shell_sensei.models import Context

PROBE_TOOLS: tuple[str, ...] = (
    "git",
    "docker",
    "kubectl",
    "python",
    "python3",
    "uv",
    "pip",
    "node",
    "npm",
    "pnpm",
    "bun",
    "code",
    "rg",
    "fd",
    "fzf",
    "jq",
    "curl",
    "wget",
    "lsof",
    "ss",
    "netstat",
    "ip",
    "ifconfig",
    "du",
    "df",
    "find",
    "ps",
    "brew",
    "apt",
    "systemctl",
    "gh",
    "make",
    "cargo",
    "go",
)

_OS_MAP: dict[str, str] = {
    "Darwin": "macOS",
    "Linux": "Linux",
    "Windows": "Windows",
}

_KNOWN_SHELLS: frozenset[str] = frozenset({"bash", "zsh", "fish", "powershell", "cmd"})


def detect_os() -> str:
    """Return normalized OS label ('Linux', 'macOS', or 'Windows')."""
    raw = platform.system()
    return _OS_MAP.get(raw, raw)


def detect_shell(os_name: str | None = None) -> str:
    """Return normalized shell name ('bash', 'zsh', 'fish', 'powershell', or 'cmd')."""
    resolved_os = os_name or detect_os()
    shell_env = os.environ.get("SHELL", "").strip()
    if shell_env:
        name = os.path.basename(shell_env).lower()
        if name.endswith(".exe"):
            name = name[:-4]
        if name == "pwsh":
            return "powershell"
        if name in _KNOWN_SHELLS:
            return name

    if resolved_os == "Windows":
        if os.environ.get("PSEXECUTIONPOLICYPREFERENCE") or os.environ.get(
            "POWERSHELL_DISTRIBUTION_CHANNEL"
        ):
            return "powershell"
        comspec = os.environ.get("COMSPEC", "").lower()
        if "cmd" in comspec:
            return "cmd"
        return "powershell"

    return "bash"


def detect_tools(probe_list: Sequence[str] = PROBE_TOOLS) -> list[str]:
    """Return tool names from probe_list found on PATH."""
    return [tool for tool in probe_list if shutil.which(tool) is not None]


def detect_context() -> Context:
    """Collect the current execution context without inspecting files or secrets."""
    os_name = detect_os()
    return Context(
        os=os_name,
        shell=detect_shell(os_name),
        cwd=os.getcwd(),
        tools=detect_tools(),
    )
