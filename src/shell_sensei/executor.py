"""Subprocess command executor with live streaming, timeouts, and output truncation."""

from __future__ import annotations

import contextlib
import os
import shutil
import signal
import subprocess
import sys
import threading
from collections.abc import Callable
from typing import IO, Any

from shell_sensei.models import ExecutionResult


def _truncation_marker(omitted: int) -> bytes:
    """Return the banner inserted between the kept head and tail of truncated output."""
    return f"\n... [truncated {omitted} bytes] ...\n".encode()


def truncate_head_tail(text: str, max_bytes: int) -> tuple[str, bool]:
    """Keep the beginning and end of text within max_bytes (UTF-8 safe)."""
    raw = text.encode("utf-8")
    if len(raw) <= max_bytes:
        return text, False
    if max_bytes <= 0:
        return "", True

    # Reserve room for the marker, split the remaining budget between head and tail,
    # then make one correction pass for the final omitted count and any excess.
    omitted = len(raw) - max_bytes
    marker = _truncation_marker(omitted)
    if len(marker) >= max_bytes:
        return raw[:max_bytes].decode("utf-8", errors="ignore"), True

    budget = max_bytes - len(marker)
    head_len = budget // 2
    tail_len = budget - head_len

    head_bytes = raw[:head_len]
    tail_bytes = raw[len(raw) - tail_len :] if tail_len > 0 else b""
    actual_omitted = max(0, len(raw) - len(head_bytes) - len(tail_bytes))
    marker = _truncation_marker(actual_omitted)

    if len(head_bytes) + len(marker) + len(tail_bytes) > max_bytes:
        excess = len(head_bytes) + len(marker) + len(tail_bytes) - max_bytes
        if tail_len >= excess:
            tail_bytes = tail_bytes[excess:]
        else:
            head_bytes = head_bytes[: max(0, len(head_bytes) - excess)]

    head = head_bytes.decode("utf-8", errors="ignore")
    tail = tail_bytes.decode("utf-8", errors="ignore")
    return f"{head}{marker.decode('utf-8')}{tail}", True


def _build_popen_spec(
    command: str, shell: str, cwd: str | None
) -> tuple[str | list[str], dict[str, Any]]:
    """Build cross-platform Popen arguments for the detected user shell."""
    kwargs: dict[str, Any] = {
        "stdout": subprocess.PIPE,
        "stderr": subprocess.PIPE,
        "text": True,
        "encoding": "utf-8",
        "errors": "replace",
        "cwd": cwd,
    }

    if os.name == "nt":
        creationflags = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
        if creationflags:
            kwargs["creationflags"] = creationflags
        if shell.lower() == "powershell":
            kwargs["shell"] = False
            return ["powershell", "-NoProfile", "-Command", command], kwargs
        kwargs["shell"] = True
        return command, kwargs

    kwargs["shell"] = True
    kwargs["start_new_session"] = True
    if shell in ("bash", "zsh", "fish"):
        resolved = shutil.which(shell)
        if resolved:
            kwargs["executable"] = resolved
    return command, kwargs


def _terminate_process_group(proc: subprocess.Popen[str]) -> None:
    """Terminate a running child process and its whole process tree."""
    if proc.poll() is not None:
        return

    if os.name == "nt":
        # proc.terminate() alone leaves grandchildren orphaned on Windows.
        try:
            subprocess.run(
                ["taskkill", "/PID", str(proc.pid), "/T", "/F"],
                capture_output=True,
                timeout=5,
                check=False,
            )
        except (OSError, subprocess.TimeoutExpired):
            with contextlib.suppress(OSError):
                proc.kill()
        with contextlib.suppress(subprocess.TimeoutExpired):
            proc.wait(timeout=2.0)
        return

    killpg = getattr(os, "killpg", None)
    if killpg is not None:
        sigkill = getattr(signal, "SIGKILL", signal.SIGTERM)
        try:
            killpg(proc.pid, signal.SIGTERM)
        except OSError:
            proc.terminate()
        try:
            proc.wait(timeout=1.0)
            return
        except subprocess.TimeoutExpired:
            try:
                killpg(proc.pid, sigkill)
            except OSError:
                proc.kill()
            with contextlib.suppress(subprocess.TimeoutExpired):
                proc.wait(timeout=2.0)
            return

    proc.terminate()
    try:
        proc.wait(timeout=1.0)
    except subprocess.TimeoutExpired:
        proc.kill()


def _drain_stream(
    pipe: IO[str] | None,
    target_buf: list[str],
    combined_buf: list[str],
    lock: threading.Lock,
    stream: bool,
    on_output: Callable[[str], None] | None,
    fallback_stream: IO[str],
) -> None:
    """Read lines from a subprocess stream, optionally echoing live output."""
    if pipe is None:
        return
    try:
        for line in iter(pipe.readline, ""):
            with lock:
                target_buf.append(line)
                combined_buf.append(line)
            if stream:
                if on_output is not None:
                    on_output(line)
                else:
                    fallback_stream.write(line)
                    fallback_stream.flush()
    finally:
        pipe.close()


def run_command(
    command: str,
    shell: str = "bash",
    cwd: str | None = None,
    timeout_seconds: int = 30,
    max_output_bytes: int = 8000,
    stream: bool = True,
    on_output: Callable[[str], None] | None = None,
) -> ExecutionResult:
    """Execute a shell command with timeout, Ctrl-C handling, and bounded capture."""
    args, popen_kwargs = _build_popen_spec(command, shell, cwd)
    proc = subprocess.Popen(args, **popen_kwargs)

    stdout_parts: list[str] = []
    stderr_parts: list[str] = []
    combined_parts: list[str] = []
    lock = threading.Lock()

    t_out = threading.Thread(
        target=_drain_stream,
        args=(proc.stdout, stdout_parts, combined_parts, lock, stream, on_output, sys.stdout),
        daemon=True,
    )
    t_err = threading.Thread(
        target=_drain_stream,
        args=(proc.stderr, stderr_parts, combined_parts, lock, stream, on_output, sys.stderr),
        daemon=True,
    )
    t_out.start()
    t_err.start()

    timed_out = False
    interrupted = False
    returncode = 1

    try:
        returncode = proc.wait(timeout=timeout_seconds)
    except subprocess.TimeoutExpired:
        timed_out = True
        _terminate_process_group(proc)
        polled = proc.poll()
        if polled is None:
            try:
                polled = proc.wait(timeout=1.0)
            except subprocess.TimeoutExpired:
                polled = None
        returncode = polled if polled is not None else 124
    except KeyboardInterrupt:
        interrupted = True
        _terminate_process_group(proc)
        returncode = 130

    t_out.join(timeout=1.0)
    t_err.join(timeout=1.0)

    raw_stdout = "".join(stdout_parts)
    raw_stderr = "".join(stderr_parts)
    raw_combined = "".join(combined_parts)

    stdout, trunc_out = truncate_head_tail(raw_stdout, max_output_bytes)
    stderr, trunc_err = truncate_head_tail(raw_stderr, max_output_bytes)
    combined, trunc_comb = truncate_head_tail(raw_combined, max_output_bytes)

    return ExecutionResult(
        returncode=returncode,
        stdout=stdout,
        stderr=stderr,
        combined_output=combined,
        timed_out=timed_out,
        interrupted=interrupted,
        truncated=trunc_out or trunc_err or trunc_comb,
    )
