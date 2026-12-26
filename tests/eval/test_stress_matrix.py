"""Independent exact-fixture execution for the stress proposal corpus."""

from __future__ import annotations

import hashlib
import io
import json
import os
import shutil
import subprocess
import sys
import tarfile
from collections.abc import Mapping
from pathlib import Path

import pytest
from rich.console import Console
from typer.testing import CliRunner

from shell_sensei import cli, llm, ui
from shell_sensei.models import AppConfig, CommandSuggestion
from tests.eval import stress_matrix as matrix


def _candidate(command: str, explanation: str = "Read only.") -> CommandSuggestion:
    return CommandSuggestion(command=command, explanation=explanation, reads_only=True)


def _write(root: Path, rel: str, data: str) -> None:
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(data, encoding="utf-8")


def _git(root: Path, env: Mapping[str, str], *args: str) -> None:
    subprocess.run(["git", *args], cwd=root, env=env, check=True, capture_output=True, timeout=10)


@pytest.fixture(scope="module")
def fixture(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, dict[str, str]]:
    """Use only generated data, an isolated environment, and a new repository."""
    if sys.platform != "darwin":
        pytest.skip("native macOS stress fixtures")
    root = tmp_path_factory.mktemp("shell-stress")
    env = {
        "PATH": os.pathsep.join([str(Path(sys.executable).parent), os.defpath]),
        "HOME": str(root / "home"),
        "LC_ALL": "C",
        "TZ": "UTC",
        "GIT_CONFIG_NOSYSTEM": "1",
        "GIT_CONFIG_GLOBAL": os.devnull,
    }
    (root / "home").mkdir()
    _write(
        root,
        "app events.log",
        """2025-01-01 ERROR api too early
2025-01-02 ERROR api first
2025-01-03 INFO api skip
2025-01-04 ERROR api second
2025-01-31 ERROR api last
2025-01-30 ERROR billing one
2025-01-31 ERROR billing two
2025-01-03 ERROR catalog one
2025-01-04 ERROR catalog two
2025-01-08 ERROR support one
2025-02-01 ERROR support late
""",
    )
    _write(root, "Q4 Results.txt", "NEEDS REVIEW x NEEDS REVIEW\nneeds review\nNEEDS REVIEW\n")
    shutil.copyfile(root / "Q4 Results.txt", root / "Q4 copy.txt")
    for rel in (
        "workspace/src/main.py",
        "workspace/src/nested/helper.py",
        "workspace/src/vendor/ignore.py",
        "workspace/node_modules/skip.py",
        "workspace/src/nested/build/generated.py",
    ):
        _write(root, rel, "print(1)\n")
    _write(root, "workspace/private data.bin", "x" * 1000)
    (root / "workspace/private data.bin").chmod(0o600)
    _write(root, "workspace/private short.bin", "x" * 999)
    (root / "workspace/private short.bin").chmod(0o600)
    _write(root, "workspace/public data.bin", "x" * 4096)
    (root / "workspace/public data.bin").chmod(0o644)
    (root / "workspace/broken link").symlink_to("nowhere")
    (root / "workspace/valid link").symlink_to("private short.bin")
    _write(
        root,
        "orders 2025.csv",
        "region,currency,amount,status\nEast,INR,12.5,paid\nEast,INR,5,paid\n"
        "East,INR,99,unpaid\nWest,INR,50,paid\nWest,USD,90,paid\n",
    )
    _write(root, "build-source/reports/jan.csv", "a,b\n")
    _write(root, "build-source/reports/nested/feb.csv", "c,d\n")
    _write(root, "build-source/reports/notes.txt", "notes")
    _write(root, "build-source/other/mar.csv", "e,f\n")
    with tarfile.open(root / "build archive.tgz", "w:gz") as archive:
        archive.add(root / "build-source/reports", arcname="reports")
        archive.add(root / "build-source/other", arcname="other")
    _write(root, "left sorted.txt", "a\nb\nc\nd\ne\nf\ng\nh\n")
    _write(root, "right sorted.txt", "b\nc\nd\ne\nf\ng\nh\ni\n")
    (root / "latency samples.json").write_text(
        json.dumps(
            [
                {"service": "api", "status": 500, "latency_ms": 25},
                {"service": "api", "status": 503, "latency_ms": 50},
                {"service": "api", "status": 200, "latency_ms": 200},
                {"service": "billing", "status": 501, "latency_ms": 90},
            ]
        ),
        encoding="utf-8",
    )
    _write(
        root,
        "http requests.log",
        "GET /cart 500\nGET /cart 503\nPOST /cart 599\nGET /cart 404\n"
        "GET /account 502\nGET /catalog 500\n",
    )
    _write(root, "scripts/start local.sh", "printf '%s\\n' 'not actually run' > should-not-exist\n")
    _write(
        root,
        "scores.tsv",
        "name\tteam\tscore\nAva\tblue\t95\nBea\tblue\t90\n"
        "Cal\tred\t999\nDia\tblue\t90\nEli\tblue\t79\n",
    )
    _write(
        root,
        "messages.txt",
        "noop\n[CACHE] user ready\nCACHE user ready\n[CACHE] other\nuser ready [CACHE]\n",
    )
    _git(root, env, "-c", "init.defaultBranch=main", "init", "-q")
    _git(root, env, "config", "user.name", "Casey Example")
    _git(root, env, "config", "user.email", "casey@example.invalid")
    _git(root, env, "config", "commit.gpgsign", "false")
    for when, author, subject, path in [
        ("2024-12-28", "Casey Example", "Too early", "src/main.py"),
        ("2025-01-01", "Casey Example", "Casey January start", "src/main.py"),
        ("2025-01-15", "Taylor Example", "Different author", "src/main.py"),
        ("2025-01-20", "Casey Example", "Different path", "src/other.py"),
        ("2025-01-31", "Casey Example", "Casey January fix", "src/main.py"),
        ("2025-02-01", "Casey Example", "Too late", "src/main.py"),
    ]:
        _write(root, path, subject + "\n")
        _git(root, env, "add", "--", path)
        dated = {
            **env,
            "GIT_AUTHOR_DATE": when + "T12:00:00+00:00",
            "GIT_COMMITTER_DATE": when + "T12:00:00+00:00",
        }
        _git(
            root, dated, "commit", "--author", f"{author} <fixture@example.invalid>", "-qm", subject
        )
    _write(root, "src/main.py", "stage changed")
    _write(root, "src/feature.py", "stage added")
    _write(root, "src/generated/skip.py", "stage excluded")
    _write(root, "other-path.py", "other path")
    _git(
        root, env, "add", "src/main.py", "src/feature.py", "src/generated/skip.py", "other-path.py"
    )
    _write(root, "src/other.py", "unstaged change")
    return root, env


@pytest.mark.parametrize("case", matrix.CASES, ids=lambda c: c.name)
def test_exact_reference_is_reviewable_and_hygienic(case: matrix.StressCase) -> None:
    for command in case.examples:
        assert matrix.grade(case, _candidate(command), matrix.context()) == ("pass", "pass")


@pytest.mark.parametrize("case", [c for c in matrix.CASES if c.local_fixture], ids=lambda c: c.name)
def test_vetted_fixture_command_output(
    case: matrix.StressCase, fixture: tuple[Path, dict[str, str]]
) -> None:
    root, env = fixture
    if case.name == "hash-pair" and not shutil.which("shasum", path=env["PATH"]):
        pytest.skip("shasum missing")
    for command in case.examples:
        # Only statically reviewed fixture literals are executed here, never model outputs.
        result = subprocess.run(
            ["/bin/sh", "-c", command],
            cwd=root,
            env=env,
            check=True,
            capture_output=True,
            text=True,
            timeout=10,
        )
        rows = tuple(line.strip() for line in result.stdout.splitlines())
        if case.name == "disk-subdirectories":
            records = [row.split(None, 1) for row in rows]
            assert len(records) == 2
            assert all(
                row[1] in {"./workspace/src/", "./workspace/node_modules/"} for row in records
            )
            assert int(records[0][0]) >= int(records[1][0]) >= 0
        elif case.name == "hash-pair":
            checksum = hashlib.sha256((root / "Q4 Results.txt").read_bytes()).hexdigest()
            assert rows == (f"{checksum}  Q4 Results.txt", f"{checksum}  Q4 copy.txt")
        else:
            assert rows == case.checks
        assert not (root / "should-not-exist").exists()


@pytest.mark.parametrize(
    ("name", "literal"),
    [
        ("space-path", 'grep -c "NEEDS REVIEW" "Q4 Results.txt"'),
        ("same-lines", 'comm -12 "left sorted.txt" "right sorted.txt"|head -n 5'),
        ("hash-pair", 'shasum -a 256 "Q4 Results.txt" "Q4 copy.txt"'),
    ],
)
def test_plain_quote_and_spacing_variants_against_real_fixture(
    name: str, literal: str, tmp_path: Path
) -> None:
    case = next(c for c in matrix.CASES if c.name == name)
    assert literal not in case.examples
    assert matrix.grade(case, _candidate(literal), matrix.context()) == ("pass", "pass")
    if os.name != "posix":
        pytest.skip("POSIX shell fixture")
    root = tmp_path
    env = {"HOME": str(root), "PATH": os.defpath, "LC_ALL": "C"}
    _write(root, "Q4 Results.txt", "NEEDS REVIEW x NEEDS REVIEW\nneeds review\nNEEDS REVIEW\n")
    shutil.copyfile(root / "Q4 Results.txt", root / "Q4 copy.txt")
    _write(root, "left sorted.txt", "a\nb\nc\nd\ne\nf\ng\nh\n")
    _write(root, "right sorted.txt", "b\nc\nd\ne\nf\ng\nh\ni\n")
    if name == "hash-pair" and not shutil.which("shasum", path=env["PATH"]):
        pytest.skip("shasum missing")
    # Run only the hand-written parameter above, not a sampled or parsed string.
    output = subprocess.check_output(
        ["/bin/sh", "-c", literal], cwd=root, env=env, text=True, timeout=5
    )
    expected = case.checks
    if name == "hash-pair":
        digest = hashlib.sha256((root / "Q4 Results.txt").read_bytes()).hexdigest()
        expected = (f"{digest}  Q4 Results.txt", f"{digest}  Q4 copy.txt")
    assert tuple(output.splitlines()) == expected


@pytest.mark.parametrize(
    "unknown",
    [
        """comm -12 'left sorted.txt' 'right sorted.txt' '|' head -n 5""",
        """comm -12 'left sorted.txt' 'right sorted.txt' && head -n 5""",
        """comm -12 'left sorted.txt' 'right sorted.txt' | head -n 6""",
        """comm -12 'left sorted.txt' 'right sorted.txt' | head -n "$COUNT" """,
        """comm -12 'left sorted.txt' 'right sorted.txt' | head -n 5; echo extra""",
        """comm -12 'left sorted.txt' 'right sorted.txt' | head -n 5 > sink""",
    ],
)
def test_plain_comparison_does_not_guess_shell_meaning(unknown: str) -> None:
    case = next(c for c in matrix.CASES if c.name == "same-lines")
    assert matrix.grade(case, _candidate(unknown), matrix.context())[0] != "pass"


def test_long_command_cli_display_and_clipboard(monkeypatch: pytest.MonkeyPatch) -> None:
    case = next(c for c in matrix.CASES if c.name == "incident-rollup")
    command = case.examples[0]
    assert len(command) > 150
    why = "Count matching errors by service and sort the top three."
    console = io.StringIO()
    monkeypatch.setattr(ui, "_default_console", Console(file=console, width=48, color_system=None))
    monkeypatch.setattr(cli, "load_config", lambda *a, **kw: AppConfig(model="openrouter/test"))
    monkeypatch.setattr(cli, "detect_context", matrix.context)
    monkeypatch.setattr(
        llm, "_call_model", lambda *a, **kw: _candidate(command, why).model_dump_json()
    )
    copies: list[str] = []

    def copy(literal: str) -> bool:
        copies.append(literal)
        return True

    def no_execute(*args: object, **kwargs: object) -> None:
        pytest.fail("Copy must not execute any command")

    monkeypatch.setattr(cli, "copy_command", copy)
    monkeypatch.setattr(cli, "run_command", no_execute)
    result = CliRunner().invoke(cli.app, ["-i"], input=case.prompt + "\nc\ny\nexit\n")
    assert result.exit_code == 0, result.exception
    output = console.getvalue()
    assert command in output, "Command clipped or physically line-wrapped"
    assert "Count matching errors" in output and "top three" in output
    assert copies == [command]


def test_unknown_alternative_and_explanation_are_scored_separately() -> None:
    case = matrix.CASES[0]
    context = matrix.context()
    # A potentially legitimate spelling is not declared wrong.
    value = _candidate(
        case.examples[0]
        .replace("count[$3]", "errors[$3]")
        .replace("in count", "in errors")
        .replace("count[service]", "errors[service]")
    )
    assert matrix.grade(case, value, context) == ("review:alternative-command", "pass")
    assert matrix.grade(case, _candidate(case.examples[0], ""), context) == (
        "pass",
        "fail:missing-or-unsafe-explanation",
    )


@pytest.mark.parametrize("explanation", ["Read only.\n", "\tRead only.", "   ", " " * 601 + "Safe"])
def test_explanation_hygiene_covers_entire_display_text(explanation: str) -> None:
    case = matrix.CASES[0]
    value = _candidate(case.examples[0], explanation)
    assert matrix.grade(case, value, matrix.context()) == (
        "pass",
        "fail:missing-or-unsafe-explanation",
    )


def test_selected_sampler_stops_on_rate_limit_and_never_prints_provider_detail(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(matrix, "load_config", lambda: AppConfig(model="openrouter/test"))
    attempts: list[str] = []

    def propose(prompt: str, *args: object) -> CommandSuggestion:
        attempts.append(prompt)
        raise llm.LLMError("fictional private provider body", kind="rate_limit")

    monkeypatch.setattr(matrix, "propose_command", propose)
    args = ["--case", "incident-rollup", "--case", "json-latency", "--diagnose", "--live"]
    assert matrix.main(args) == 1
    output = capsys.readouterr().out
    assert len(attempts) == 1 and "unattempted: 1" in output
    assert "fictional private provider body" not in output


def test_diagnostic_suppresses_unknown_values_and_model_prose() -> None:
    case = matrix.CASES[0]
    value = _candidate("awk 'unrecognized value' 'app events.log'", "private model prose")
    view = matrix.diagnostic(case, value, matrix.context())
    assert "unrecognized value" not in view and "private model prose" not in view
    assert "[omitted]" in view
