"""Explicit literal clipboard copy, with a manual fallback in the caller."""

from __future__ import annotations

import subprocess
import sys


def copy_command(command: str) -> bool:
    """Copy exact UTF-8 bytes on macOS, never invoking a shell or adding a newline."""
    if sys.platform != "darwin":
        return False
    try:
        subprocess.run(
            ["/usr/bin/pbcopy"],
            input=command.encode("utf-8"),
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=True,
            timeout=5,
        )
    except (OSError, subprocess.SubprocessError):
        return False
    return True
