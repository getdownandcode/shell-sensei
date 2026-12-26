"""Subprocess command executor with live streaming, timeouts, and output truncation."""

from __future__ import annotations

import codecs
import contextlib
import io
import os
import shutil
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from typing import IO, Any, cast

from shell_sensei.models import ExecutionResult

_READ_BYTES = 8192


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
        "cwd": cwd,
    }

    if os.name == "nt":
        creationflags = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
        if creationflags:
            kwargs["creationflags"] = creationflags
    else:
        kwargs["start_new_session"] = True

    shell = shell.lower()
    if shell == "powershell":
        executable = shutil.which("pwsh") or shutil.which("powershell")
        if executable is None:
            raise FileNotFoundError("PowerShell is not installed or not on PATH")
        return [executable, "-NoProfile", "-Command", command], kwargs

    if shell in ("bash", "zsh", "fish", "sh"):
        executable = shutil.which(shell)
        if executable is None:
            raise FileNotFoundError(f"Shell '{shell}' is not installed or not on PATH")
        # shell=True on Windows selects cmd.exe, regardless of SHELL.
        # Use the approved shell directly so syntax is interpreted only once.
        return [executable, "-c", command], kwargs

    if shell == "cmd" and os.name == "nt":
        kwargs["shell"] = True
        return command, kwargs
    raise FileNotFoundError(f"Shell '{shell}' is not supported on this platform")


def _terminate_process_group(proc: subprocess.Popen[bytes]) -> None:
    """Terminate a running child process and its whole process tree."""
    if os.name == "nt":
        if proc.poll() is not None:
            return
        # proc.terminate() alone leaves grandchildren orphaned on Windows.
        try:
            killed = subprocess.run(
                ["taskkill", "/PID", str(proc.pid), "/T", "/F"],
                capture_output=True,
                timeout=5,
                check=False,
            )
            if killed.returncode != 0 and proc.poll() is None:
                proc.kill()
        except (OSError, subprocess.TimeoutExpired):
            with contextlib.suppress(OSError):
                proc.kill()
        with contextlib.suppress(subprocess.TimeoutExpired):
            proc.wait(timeout=2.0)
        return

    killpg = getattr(os, "killpg", None)
    if killpg is not None:
        sigkill = getattr(signal, "SIGKILL", signal.SIGTERM)
        # The shell can exit before a descendant that still owns a pipe.
        # Signal the dedicated process group even if its leader was reaped.
        try:
            killpg(proc.pid, signal.SIGTERM)
            # Do not reap the group leader before our final signal. Its PID
            # must not become available for an unrelated process group.
            time.sleep(0.1)
            killpg(proc.pid, sigkill)
        except OSError:
            # ESRCH (already gone), or EPERM on a just-emptied Darwin group.
            # Popen.kill checks the direct child's liveness before signaling.
            with contextlib.suppress(OSError):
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
    pipe: IO[bytes] | None,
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
            # read1 returns already-flushed bytes even without a trailing newline.
            # A decoder per pipe preserves UTF-8 and CRLF across chunk boundaries.
            reader = cast(io.BufferedReader, pipe)
            decoder = io.IncrementalNewlineDecoder(
                codecs.getincrementaldecoder("utf-8")(errors="replace"), translate=True
            )
            while True:
                raw = reader.read1(_READ_BYTES)
                chunk = decoder.decode(raw, final=not raw)
                if chunk:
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
                if not raw:
                    break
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
        # Pipe readers signal completion without Popen.wait(timeout)'s polling
        # delay. Both streams and the shell share the same wall-clock budget.
        deadline = time.monotonic() + timeout_seconds
        for reader in (t_out, t_err):
            reader.join(timeout=max(0.0, deadline - time.monotonic()))
            if reader.is_alive():
                raise subprocess.TimeoutExpired(command, timeout_seconds)
        returncode = proc.wait(timeout=max(0.0, deadline - time.monotonic()))
    except subprocess.TimeoutExpired:
        timed_out = True
        _terminate_process_group(proc)
        polled = proc.poll()
        if polled is None:
            try:
                polled = proc.wait(timeout=1.0)
            except subprocess.TimeoutExpired:
                polled = None
        returncode = polled or 124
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
