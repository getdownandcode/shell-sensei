"""Bounded reads for the real POSIX terminal integration tests."""

from __future__ import annotations

import errno
import os
import select
from time import monotonic


def read_chunk(master: int) -> bytes:
    """A hung-up PTY reports EIO on Linux and an empty read on Darwin."""
    try:
        data = os.read(master, 65536)
    except OSError as exc:
        if exc.errno != errno.EIO:
            raise
        raise EOFError("PTY closed") from exc
    if not data:
        raise EOFError("PTY closed")
    return data


def read_until(master: int, needle: bytes, *, timeout: float = 10) -> bytes:
    data = bytearray()
    deadline = monotonic() + timeout
    while needle not in data:
        remaining = deadline - monotonic()
        if remaining <= 0 or not select.select([master], [], [], remaining)[0]:
            raise TimeoutError(f"Timed out waiting for {needle!r}: {bytes(data[-1000:])!r}")
        try:
            chunk = read_chunk(master)
        except EOFError as exc:
            raise EOFError(f"PTY closed waiting for {needle!r}: {bytes(data[-1000:])!r}") from exc
        # Answer even if the cursor-position query crosses a read boundary.
        before = len(data)
        data.extend(chunk)
        for _ in range(data.count(b"\x1b[6n", max(0, before - 3))):
            os.write(master, b"\x1b[1;1R")
        if len(data) > 1024 * 1024:
            raise AssertionError("PTY exceeded the output limit without completing the exchange")
    return bytes(data)
