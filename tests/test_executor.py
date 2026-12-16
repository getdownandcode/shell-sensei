"""Tests for subprocess execution, streaming, timeouts, and output truncation."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from shell_sensei.executor import run_command, truncate_head_tail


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
        shell="bash",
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
    res = run_command(cmd, shell="bash", timeout_seconds=10, stream=False)
    assert res.returncode == 7
    assert res.timed_out is False
    assert "oops" in res.stderr
    assert "oops" in res.combined_output


def test_run_command_timeout() -> None:
    cmd = f'"{sys.executable}" -c "import time; time.sleep(5)"'
    res = run_command(cmd, shell="bash", timeout_seconds=1, stream=False)
    assert res.timed_out is True
    assert res.returncode != 0


def test_run_command_truncates_large_output() -> None:
    cmd = f"\"{sys.executable}\" -c \"print('A' * 2000); print('Z' * 2000)\""
    res = run_command(cmd, shell="bash", timeout_seconds=10, max_output_bytes=500, stream=False)
    assert res.returncode == 0
    assert res.truncated is True
    assert res.stdout.startswith("AAAA")
    assert res.stdout.rstrip().endswith("ZZZZ")
    assert len(res.combined_output.encode("utf-8")) <= 500


def test_run_command_streams_long_lines_in_bounded_chunks() -> None:
    streamed: list[str] = []
    cmd = f'"{sys.executable}" -c "import sys; sys.stdout.write(\'x\' * 50000)"'
    result = run_command(cmd, max_output_bytes=500, on_output=streamed.append)

    assert result.returncode == 0
    assert result.truncated
    assert len(result.stdout.encode("utf-8")) <= 500
    assert "".join(streamed) == "x" * 50000
    assert max(map(len, streamed)) <= 8192


@pytest.mark.skipif(os.name == "nt", reason="POSIX process-group semantics")
def test_timeout_kills_grandchildren_no_orphans(tmp_path: Path) -> None:
    pidfile = tmp_path / "grandchild.pid"
    cmd = f"bash -c 'sleep 30 & echo $! > {pidfile}; wait'"
    res = run_command(cmd, shell="bash", timeout_seconds=2, stream=False)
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

    res = run_command("sleep 10", shell="bash", timeout_seconds=10, stream=False)
    assert res.interrupted is True
    assert res.returncode == 130
