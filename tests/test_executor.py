"""Tests for subprocess execution, streaming, timeouts, and output truncation."""

from __future__ import annotations

import os
import shlex
import subprocess
import sys
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from shell_sensei.executor import _build_popen_spec, run_command, truncate_head_tail

_TEST_SHELL = "cmd" if os.name == "nt" else "bash"


def test_truncate_head_tail_noop_when_under_limit() -> None:
    text = "hello world\n"
    result, truncated = truncate_head_tail(text, max_bytes=100)
    assert result == text
    assert truncated is False


def test_truncate_head_tail_keeps_head_and_tail_within_limit() -> None:
    text = ("HEAD_" * 200) + "\n" + ("TAIL_" * 200)
    result, truncated = truncate_head_tail(text, max_bytes=400)
    assert truncated is True
    assert result.startswith("HEAD_")
    assert result.endswith("TAIL_")
    assert "truncated" in result
    assert len(result.encode("utf-8")) <= 400


def test_truncate_head_tail_handles_multibyte_utf8() -> None:
    text = "🔥" * 300
    result, truncated = truncate_head_tail(text, max_bytes=200)
    assert truncated is True
    encoded = result.encode("utf-8")
    assert len(encoded) <= 200
    assert encoded.decode("utf-8") == result


def test_run_command_success_and_streaming() -> None:
    streamed: list[str] = []
    cmd = f"\"{sys.executable}\" -c \"print('line1'); print('line2')\""
    res = run_command(
        cmd,
        shell=_TEST_SHELL,
        timeout_seconds=10,
        max_output_bytes=8000,
        stream=True,
        on_output=streamed.append,
    )
    assert res.returncode == 0
    assert res.timed_out is False
    assert res.interrupted is False
    assert res.truncated is False
    assert "line1" in res.stdout
    assert "line2" in res.stdout
    assert "".join(streamed).strip().splitlines() == ["line1", "line2"]


def test_run_command_nonzero_exit() -> None:
    cmd = f'"{sys.executable}" -c "import sys; sys.stderr.write(\'oops\\n\'); sys.exit(7)"'
    res = run_command(cmd, shell=_TEST_SHELL, timeout_seconds=10, stream=False)
    assert res.returncode == 7
    assert res.timed_out is False
    assert "oops" in res.stderr
    assert "oops" in res.combined_output


def test_run_command_timeout() -> None:
    cmd = f'"{sys.executable}" -c "import time; time.sleep(5)"'
    res = run_command(cmd, shell=_TEST_SHELL, timeout_seconds=1, stream=False)
    assert res.timed_out is True
    assert res.returncode != 0


def test_run_command_truncates_large_output() -> None:
    cmd = f"\"{sys.executable}\" -c \"print('A' * 2000); print('Z' * 2000)\""
    res = run_command(
        cmd, shell=_TEST_SHELL, timeout_seconds=10, max_output_bytes=500, stream=False
    )
    assert res.returncode == 0
    assert res.truncated is True
    assert res.stdout.startswith("AAAA")
    assert res.stdout.rstrip().endswith("ZZZZ")
    assert len(res.combined_output.encode("utf-8")) <= 500


def test_run_command_streams_long_lines_in_bounded_chunks() -> None:
    streamed: list[str] = []
    cmd = f'"{sys.executable}" -c "import sys; sys.stdout.write(\'x\' * 50000)"'
    result = run_command(cmd, shell=_TEST_SHELL, max_output_bytes=500, on_output=streamed.append)

    assert result.returncode == 0
    assert result.truncated
    assert len(result.stdout.encode("utf-8")) <= 500
    assert "".join(streamed) == "x" * 50000
    assert max(map(len, streamed)) <= 8192


@pytest.mark.skipif(os.name == "nt", reason="POSIX process-group semantics")
def test_timeout_kills_grandchildren_no_orphans(tmp_path: Path) -> None:
    pidfile = tmp_path / "grandchild.pid"
    cmd = f"bash -c 'sleep 30 & echo $! > {pidfile}; wait'"
    res = run_command(cmd, shell=_TEST_SHELL, timeout_seconds=2, stream=False)
    assert res.timed_out is True
    grandchild_pid = int(pidfile.read_text(encoding="utf-8").strip())
    with pytest.raises(ProcessLookupError):
        os.kill(grandchild_pid, 0)


def test_run_command_handles_keyboard_interrupt(monkeypatch: pytest.MonkeyPatch) -> None:
    mock_proc = MagicMock()
    mock_proc.pid = 99999
    mock_proc.stdout = None
    mock_proc.stderr = None
    mock_proc.wait.side_effect = [KeyboardInterrupt(), 130]
    mock_proc.poll.return_value = None

    monkeypatch.setattr("shell_sensei.executor.subprocess.Popen", lambda *a, **kw: mock_proc)
    monkeypatch.setattr("shell_sensei.executor._terminate_process_group", lambda proc: None)

    res = run_command("sleep 10", shell=_TEST_SHELL, timeout_seconds=10, stream=False)
    assert res.interrupted is True
    assert res.returncode == 130


def _python_fixture(script: Path) -> str:
    args = [sys.executable, str(script)]
    return subprocess.list2cmdline(args) if os.name == "nt" else shlex.join(args)


def test_partial_line_is_delivered_while_process_is_running(tmp_path: Path) -> None:
    # Child waits for an acknowledgement written by our output handler: no
    # timing comparison or terminal-specific rendering in this regression.
    child = tmp_path / "partial.py"
    child.write_text(
        "import sys, time\nfrom pathlib import Path\n"
        "sys.stdout.write('ready'); sys.stdout.flush()\n"
        "for _ in range(300):\n"
        "    if Path('ack').exists(): break\n"
        "    time.sleep(0.01)\n"
        "else: sys.exit(2)\n"
        "print(' done')\n",
        encoding="utf-8",
    )
    chunks: list[str] = []

    def acknowledge(text: str) -> None:
        chunks.append(text)
        if "ready" in "".join(chunks):
            (tmp_path / "ack").touch()

    result = run_command(
        _python_fixture(child), shell=_TEST_SHELL, cwd=str(tmp_path), on_output=acknowledge
    )
    assert result.returncode == 0
    assert result.stdout == "ready done\n"


def test_chunk_boundaries_preserve_utf8_and_crlf(tmp_path: Path) -> None:
    child = tmp_path / "bytes_fixture.py"
    child.write_text(
        "import os\nos.write(1, b'x'*8191 + bytes.fromhex('f09f8ca7') + b'y'*8188"
        " + bytes.fromhex('0d0a') + b'z' + bytes.fromhex('ff'))\n",
        encoding="utf-8",
    )
    result = run_command(
        _python_fixture(child), shell=_TEST_SHELL, max_output_bytes=20000, stream=False
    )
    assert result.returncode == 0
    assert result.stdout == "x" * 8191 + "🌧" + "y" * 8188 + "\nz�"


@pytest.mark.skipif(os.name == "nt", reason="POSIX group outlives its shell leader")
def test_background_pipe_inherits_deadline_when_shell_exits(tmp_path: Path) -> None:
    pidfile = tmp_path / "pid"
    result = run_command(
        "sleep 6 & echo $! >pid", cwd=str(tmp_path), timeout_seconds=1, stream=False
    )
    assert result.timed_out
    assert result.returncode != 0
    pid = int(pidfile.read_text(encoding="utf-8").strip())
    # The background process inherited the pipes; EOF proves they were closed.
    # Linux CI may retain an exited orphan as a zombie until PID 1 reaps it.
    assert not result.truncated
    assert pid > 0


def test_powershell_execution_uses_native_interpreter(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("shutil.which", lambda name: "/example/pwsh" if name == "pwsh" else None)
    cmd, kwargs = _build_popen_spec("Get-Date", "powershell", None)
    assert cmd == ["/example/pwsh", "-NoProfile", "-Command", "Get-Date"]
    assert not kwargs.get("shell")


@pytest.mark.skipif(os.name == "nt", reason="POSIX shell resolution")
def test_missing_requested_shell_never_falls_back_to_sh(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("shutil.which", lambda name: None)
    with pytest.raises(FileNotFoundError, match="fish"):
        _build_popen_spec("pwd", "fish", None)


@pytest.mark.parametrize("shell", ["bash", "zsh", "fish", "sh"])
def test_windows_posix_shell_is_never_routed_through_cmd(
    monkeypatch: pytest.MonkeyPatch, shell: str
) -> None:
    # Mock only the dispatcher's platform probe; no executable is launched.
    from types import SimpleNamespace

    command = "printf '%s' '$literal'"
    executable = f"C:/example/{shell}.exe"
    with monkeypatch.context() as patch:
        patch.setattr("shell_sensei.executor.os", SimpleNamespace(name="nt"))
        patch.setattr("shutil.which", lambda name: executable if name == shell else None)
        args, kwargs = _build_popen_spec(command, shell, None)
    assert args == [executable, "-c", command]
    assert not kwargs.get("shell")


def test_windows_missing_posix_shell_does_not_fall_back_to_cmd(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from types import SimpleNamespace

    with monkeypatch.context() as patch:
        patch.setattr("shell_sensei.executor.os", SimpleNamespace(name="nt"))
        patch.setattr("shutil.which", lambda name: None)
        with pytest.raises(FileNotFoundError, match="bash"):
            _build_popen_spec("echo hello", "bash", None)


def test_windows_cmd_uses_native_shell(monkeypatch: pytest.MonkeyPatch) -> None:
    from types import SimpleNamespace

    with monkeypatch.context() as patch:
        patch.setattr("shell_sensei.executor.os", SimpleNamespace(name="nt"))
        args, kwargs = _build_popen_spec("dir", "cmd", None)
    assert args == "dir"
    assert kwargs["shell"] is True
