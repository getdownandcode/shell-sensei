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

_READ_CHARS = 4096


def _truncation_marker(omitted: int) -> bytes:
    """Return the banner inserted between the kept head and tail of truncated output."""
    return f"\n... [truncated {omitted} bytes] ...\n".encode()


class _OutputCapture:
    """Keep only the leading and trailing bytes as subprocess output arrives."""

    def __init__(self, max_bytes: int) -> None:
        self.max_bytes = max(0, max_bytes)
        self.finished = False
        self._total_bytes = 0
        self._head = bytearray()
        self._tail = b""

    def append(self, chunk: bytes) -> None:
        self._total_bytes += len(chunk)
        if not self.max_bytes:
            return

        self._head.extend(chunk[: self.max_bytes - len(self._head)])
        self._tail = (self._tail + chunk[-self.max_bytes :])[-self.max_bytes :]

    def text(self) -> tuple[str, bool]:
        if self._total_bytes <= self.max_bytes:
            return self._head.decode("utf-8"), False

        # The total byte count bounds the width of the omitted byte count.
        budget = self.max_bytes - len(_truncation_marker(self._total_bytes))
        if budget <= 0:
            return self._head.decode("utf-8", errors="ignore"), True

        head_size = budget // 2
        tail_size = budget - head_size
        head = self._head[:head_size].decode("utf-8", errors="ignore")
        tail = self._tail[-tail_size:].decode("utf-8", errors="ignore")
        omitted = self._total_bytes - len(head.encode("utf-8")) - len(tail.encode("utf-8"))
        return f"{head}{_truncation_marker(omitted).decode('utf-8')}{tail}", True


def truncate_head_tail(text: str, max_bytes: int) -> tuple[str, bool]:
    """Keep the beginning and end of text within a UTF-8 byte limit."""
    capture = _OutputCapture(max_bytes)
    capture.append(text.encode("utf-8"))
    return capture.text()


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
    capture: _OutputCapture,
    combined: _OutputCapture,
    lock: threading.Lock,
    stream: bool,
    on_output: Callable[[str], None] | None,
    fallback_stream: IO[str],
) -> None:
    """Drain a subprocess pipe without buffering unbounded lines."""
    if pipe is not None:
        with pipe:
            while chunk := pipe.readline(_READ_CHARS):
                data = chunk.encode("utf-8")
                with lock:
                    capture.append(data)
                    combined.append(data)
                if stream:
                    if on_output is not None:
                        on_output(chunk)
                    else:
                        fallback_stream.write(chunk)
                        fallback_stream.flush()
    with lock:
        capture.finished = True


def run_command(
    command: str,
    shell: str = "bash",
    cwd: str | None = None,
    timeout_seconds: int = 30,
    max_output_bytes: int = 8000,
    stream: bool = True,
    on_output: Callable[[str], None] | None = None,
) -> ExecutionResult:
    """Execute with bounded capture and optionally forward live output chunks."""
    args, popen_kwargs = _build_popen_spec(command, shell, cwd)
    proc = subprocess.Popen(args, **popen_kwargs)

    stdout_capture = _OutputCapture(max_output_bytes)
    stderr_capture = _OutputCapture(max_output_bytes)
    combined_capture = _OutputCapture(max_output_bytes)
    lock = threading.Lock()

    t_out = threading.Thread(
        target=_drain_stream,
        args=(proc.stdout, stdout_capture, combined_capture, lock, stream, on_output, sys.stdout),
        daemon=True,
    )
    t_err = threading.Thread(
        target=_drain_stream,
        args=(proc.stderr, stderr_capture, combined_capture, lock, stream, on_output, sys.stderr),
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

    with lock:
        stdout, trunc_out = stdout_capture.text()
        stderr, trunc_err = stderr_capture.text()
        combined, trunc_comb = combined_capture.text()
        finished = stdout_capture.finished and stderr_capture.finished

    return ExecutionResult(
        returncode=returncode,
        stdout=stdout,
        stderr=stderr,
        combined_output=combined,
        timed_out=timed_out,
        interrupted=interrupted,
        truncated=trunc_out or trunc_err or trunc_comb or not finished,
    )
