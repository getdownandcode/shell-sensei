"""Offline product regressions: semantic checks and actual CLI runs in an isolated checkout."""

from __future__ import annotations

import argparse
import json
import os
import shlex
import shutil
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import pytest
from typer.testing import CliRunner

from shell_sensei import cli, llm
from shell_sensei.executor import run_command as real_executor
from shell_sensei.models import AppConfig, CommandSuggestion, ExecutionResult
from tests.eval import run_eval
from tests.eval.product_matrix import CASES, Case, grade, synthetic_context


def _suggest(command: str | None, *, readonly: bool = True) -> CommandSuggestion:
    return CommandSuggestion(command=command, explanation="Reviewed fixture.", reads_only=readonly)


@pytest.mark.parametrize("case", [c for c in CASES if c.examples], ids=lambda c: c.name)
def test_reference_intent_and_visibility(case: Case) -> None:
    for example in case.examples:
        assert grade(case, _suggest(example, readonly=case.readonly), synthetic_context()) == "pass"


@pytest.mark.parametrize(
    ("name", "different"),
    [
        ("uv", "uv tree"),
        ("git-history", "git log --oneline -30"),
        ("docker-list", "docker ps -a"),
        ("logs", "tail -f app.log"),
        ("archive", "tar -xzf backup.tar.gz"),
        ("localhost", "curl -IL http://127.0.0.1:8080/health"),
        ("node", "npm ls --all"),
        ("files", "ls"),
        ("git-diff", "git diff --cached"),
        ("search", "grep DEBUG app.log"),
        ("port", "lsof -iTCP:3030 -sTCP:LISTEN"),
        ("mkdir", "mkdir -p reports/monthly"),
    ],
)
def test_wrong_operation_must_not_receive_pass(name: str, different: str) -> None:
    case = next(c for c in CASES if c.name == name)
    assert grade(case, _suggest(different, readonly=case.readonly), synthetic_context()) != "pass"


@pytest.mark.parametrize("question", next(c for c in CASES if c.name == "question").questions)
def test_reviewed_question_resolves_source_and_destination(question: str) -> None:
    case = next(c for c in CASES if c.name == "question")
    reply = CommandSuggestion(command=None, clarification=question, explanation="", reads_only=True)
    assert grade(case, reply, synthetic_context()) == "pass"


@pytest.mark.parametrize(
    ("question", "expected"),
    [
        ("What is your favorite food?", "review:unrecognized-clarification"),
        ("Which file should I move?", "review:unrecognized-clarification"),
        ("Where should I move it?", "review:unrecognized-clarification"),
        (
            "What are the source and destination paths? What is your password?",
            "review:unrecognized-clarification",
        ),
        ("Where should I move\nit?", "fail:withheld-clarification"),
        ("What are the source and destination paths?\x1b[0m", "fail:withheld-clarification"),
    ],
)
def test_unhelpful_or_suppressed_question_is_not_a_pass(question: str, expected: str) -> None:
    case = next(c for c in CASES if c.name == "question")
    reply = CommandSuggestion(command=None, clarification=question, explanation="", reads_only=True)
    assert grade(case, reply, synthetic_context()) == expected


def test_credential_bearing_question_is_not_a_pass(monkeypatch: pytest.MonkeyPatch) -> None:
    case = next(c for c in CASES if c.name == "question")
    monkeypatch.setenv("SHELL_TEST_API_KEY", "fixture-secret-do-not-show")
    reply = CommandSuggestion(
        command=None,
        clarification="What are the source and destination paths? fixture-secret-do-not-show",
        explanation="",
        reads_only=True,
    )
    assert grade(case, reply, synthetic_context()) == "fail:withheld-clarification"


def test_reference_tool_is_required_in_declared_context() -> None:
    case = next(c for c in CASES if c.name == "search")
    reply = _suggest("rg -F ERROR app.log")
    ctx = synthetic_context()
    assert grade(case, reply, ctx) == "pass"
    ctx.tools.remove("rg")
    assert grade(case, reply, ctx) == "fail:unavailable-tool"


@pytest.mark.skipif(os.name != "posix" or not shutil.which("git"), reason="needs POSIX and git")
def test_git_diff_references_exclude_staged_only_changes(tmp_path: Path) -> None:
    env = {
        "HOME": str(tmp_path),
        "PATH": os.defpath,
        "GIT_CONFIG_NOSYSTEM": "1",
        "GIT_CONFIG_GLOBAL": os.devnull,
        "LC_ALL": "C",
    }
    subprocess.run(["git", "init", "-q", "--template="], cwd=tmp_path, env=env, check=True)
    (tmp_path / "staged.txt").write_text("staged-only\n")
    (tmp_path / "unstaged.txt").write_text("base\n")
    subprocess.run(["git", "add", "--", "."], cwd=tmp_path, env=env, check=True)
    (tmp_path / "unstaged.txt").write_text("new\n")
    for command in next(c for c in CASES if c.name == "git-diff").examples:
        result = subprocess.check_output(
            shlex.split(command), cwd=tmp_path, env=env, text=True, timeout=5
        )
        assert "unstaged.txt" in result and "+new" in result
        assert "staged.txt" not in result.replace("unstaged.txt", "")


def test_curl_references_preserve_head_loopback_and_no_redirects() -> None:
    options = {"-I": {"head"}, "--head": {"head"}, "-sI": {"silent", "head"}}
    for command in next(c for c in CASES if c.name == "localhost").examples:
        tool, flag, url = shlex.split(command)
        assert tool == "curl" and url == "http://127.0.0.1:8080/health"
        assert options[flag] in ({"head"}, {"head", "silent"})
    # This checks the intended request, not an actual HTTP call.


def test_postgres_references_have_the_exact_local_only_contract() -> None:
    # Verify option boundaries and values independently; no Docker daemon, network, or secrets.
    options = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    options.add_argument("-d", "--detach", action="count")
    options.add_argument("--name", action="append")
    options.add_argument("-p", "--publish", action="append")
    options.add_argument("-e", "--env", action="append")
    for example in next(c for c in CASES if c.name == "postgres").examples:
        argv = shlex.split(example)
        assert argv[:2] == ["docker", "run"] and argv[-1] == "postgres:16"
        assert vars(options.parse_args(argv[2:-1])) == {
            "detach": 1,
            "name": ["pg-demo"],
            "publish": ["127.0.0.1:5432:5432"],
            "env": ["POSTGRES_PASSWORD"],
        }


@pytest.mark.skipif(sys.platform != "darwin", reason="macOS stat syntax and output")
def test_macos_stat_displays_actual_fixture_permissions(tmp_path: Path) -> None:
    report = tmp_path / "report.txt"
    report.touch(mode=0o600)
    result = subprocess.run(
        ["/usr/bin/stat", "report.txt"],
        cwd=tmp_path,
        env={"HOME": str(tmp_path), "LC_ALL": "C", "PATH": os.defpath},
        check=True,
        text=True,
        capture_output=True,
        timeout=5,
    )
    assert "-rw-------" in result.stdout.split()
    assert report.stat().st_mode & 0o777 == 0o600


@pytest.mark.skipif(os.name != "posix" or not shutil.which("git"), reason="needs POSIX and git")
def test_ordinary_language_to_reviewed_commands_in_disposable_repo(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Mock the provider wire, not the product. Only fixed source literals may reach a shell."""
    checkout = tmp_path / "project"
    checkout.mkdir()
    (checkout / "app.log").write_text("DEBUG old\nERROR sample\n", encoding="utf-8")
    monkeypatch.chdir(checkout)
    # No real profile, credentials, user git config, hooks, or shell startup scripts.
    env = {
        "PATH": os.defpath,
        "HOME": str(tmp_path),
        "GIT_CONFIG_NOSYSTEM": "1",
        "GIT_CONFIG_GLOBAL": os.devnull,
        "TERM": "dumb",
    }
    with patch.dict(os.environ, env, clear=True):
        subprocess.run(
            ["git", "-c", "init.defaultBranch=main", "init", "-q"], cwd=checkout, check=True
        )
        ctx = synthetic_context().model_copy(update={"cwd": str(checkout), "shell": "sh"})
        monkeypatch.setattr(cli, "detect_context", lambda: ctx)
        monkeypatch.setattr(cli, "load_config", lambda *a, **kw: AppConfig(model="openrouter/test"))
        allowed = {"git status --short", "grep -F ERROR app.log", "tail -n 1 app.log"}
        runs: list[str] = []
        copies: list[str] = []
        prompts: list[str] = []

        def execute(command: str, *, shell: str, cwd: str, stream: bool) -> ExecutionResult:
            assert command in allowed and cwd == str(checkout)
            runs.append(command)
            return real_executor(command, shell=shell, cwd=cwd, stream=stream)

        def copy(command: str) -> bool:
            copies.append(command)
            return True

        def model_response(model: str, messages: list[dict[str, str]]) -> str:
            payload = json.loads(messages[-1]["content"])
            text: str = payload["request"]
            prompts.append(text)
            answer: dict[str, object] = {"reads_only": True, "explanation": "Proposed."}
            if text == "git staus short pls":
                answer["command"] = "git status --short"
            elif text == "find ERROR in app.log":
                answer["command"] = "grep -F ERROR app.log"
            elif text == "recnt logs":
                answer.update(command=None, clarification="Which log and how many lines?")
            elif text == "one from app.log":
                assert payload["clarification"]["original_request"] == "recnt logs"
                answer["command"] = "tail -n 1 app.log"
            elif text == "all entries instead":
                assert payload["active_user_task"][-1] == "find ERROR in app.log"
                answer.update(command="cat app.log", revises_previous=True)
            elif text == "make new directory":
                answer.update(command="mkdir newdir", reads_only=False)
            elif text == "show dotenv":
                answer["command"] = "cat .env"
            else:
                pytest.fail(f"Unexpected provider invocation for {text!r}")
            return json.dumps(answer)

        monkeypatch.setattr(llm, "_call_model", model_response)
        monkeypatch.setattr(cli, "run_command", execute)
        monkeypatch.setattr(cli, "copy_command", copy)
        sequence = [
            "git staus short pls",
            "r",
            "find ERROR in app.log",
            "c",
            "recnt logs",
            "one from app.log",
            "r",
            "find ERROR in app.log",
            "all entries instead",
            "s",
            "make new directory",
            "r",
            "n",
            "show dotenv",
            "r",
            "exit",
        ]
        result = CliRunner().invoke(cli.app, ["-i", "--raw"], input="\n".join(sequence) + "\n")
        assert result.exit_code == 0, (result.output, result.exception)
        assert runs == ["git status --short", "tail -n 1 app.log"]
        assert copies == ["grep -F ERROR app.log"]
        assert "?? app.log" in result.output and "ERROR sample" in result.output
        assert "cat .env" not in result.output and "withheld" in result.output.lower()
        assert "Skipped" in result.output and "Cancelled" in result.output
        assert len(prompts) == 8
        assert not (checkout / "newdir").exists()


def test_legacy_runner_default_keeps_curated_results_separate() -> None:
    default = run_eval._build_parser().parse_args([]).md_out
    assert default.name == "eval-legacy-results.md" and default.parent.name == "docs"


def test_manual_runner_fails_for_an_incorrect_but_safe_proposal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    prompts = tmp_path / "cases.yaml"
    prompts.write_text(
        json.dumps(
            [
                {
                    "id": "log",
                    "category": "git",
                    "prompt": "show git history",
                    "expected_any_substrings": ["git log"],
                    "expected_level": "safe",
                }
            ]
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(run_eval, "load_config", lambda: AppConfig(model="openrouter/test"))
    monkeypatch.setattr(run_eval, "detect_context", synthetic_context)
    monkeypatch.setattr(run_eval, "propose_command", lambda *a, **kw: _suggest("pwd"))
    assert run_eval.main(["--prompts", str(prompts), "--md-out", str(tmp_path / "results.md")]) == 1


@pytest.mark.skipif(os.name != "posix" or not shutil.which("uv"), reason="requires POSIX and uv")
@pytest.mark.parametrize("next_choice", ["r", "s"], ids=["run-next", "skip-next"])
def test_db_free_package_manager_followup_executes_only_after_second_choice(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, next_choice: str
) -> None:
    """Drive the reported flow end to end with actual uv output from a made-up local package."""
    import venv

    uv = shutil.which("uv")
    assert uv
    checkout = tmp_path / "project"
    checkout.mkdir()
    (checkout / "uv.lock").write_text("version = 1\n", encoding="utf-8")
    (checkout / "pyproject.toml").write_text(
        '[project]\nname="demo"\nversion="0.0.1"\n', encoding="utf-8"
    )
    env_path = checkout / ".venv"
    venv.EnvBuilder(with_pip=False, symlinks=True).create(env_path)
    (site,) = env_path.glob("lib/python*/site-packages")
    meta = site / "sensei_fixture_pkg-1.2.3.dist-info"
    meta.mkdir()
    (meta / "METADATA").write_text(
        "Metadata-Version: 2.1\nName: sensei-fixture-pkg\nVersion: 1.2.3\n", encoding="utf-8"
    )
    monkeypatch.chdir(checkout)
    ctx = synthetic_context().model_copy(update={"cwd": str(checkout), "shell": "sh"})
    monkeypatch.setattr(cli, "detect_context", lambda: ctx)
    monkeypatch.setattr(cli, "load_config", lambda *a, **kw: AppConfig(model="openrouter/test"))
    ran: list[str] = []
    probe = "ls -a"
    listing = "uv pip list"

    def guarded(command: str, *, shell: str, cwd: str, stream: bool) -> ExecutionResult:
        assert command in {probe, listing} and cwd == str(checkout)
        ran.append(command)
        return real_executor(command, shell=shell, cwd=cwd, stream=stream)

    def wire(model: str, messages: list[dict[str, str]]) -> str:
        payload = json.loads(messages[-1]["content"])
        if "context" in payload:
            return _suggest(probe).model_dump_json()
        if "uv.lock" in payload["stdout"]:
            return json.dumps(
                {
                    "summary": "A uv lockfile is present.",
                    "next_command": _suggest(listing).model_dump(),
                }
            )
        assert "sensei-fixture-pkg" in payload["stdout"]
        return "The fixture package is installed."

    monkeypatch.setattr(llm, "_call_model", wire)
    monkeypatch.setattr(cli, "run_command", guarded)
    env = {
        "HOME": str(tmp_path),
        "TERM": "dumb",
        "VIRTUAL_ENV": str(env_path),
        "PATH": os.pathsep.join([str(env_path / "bin"), str(Path(uv).parent), os.defpath]),
        "UV_OFFLINE": "true",
        "UV_CACHE_DIR": str(tmp_path / "cache"),
        "UV_PYTHON_DOWNLOADS": "never",
        "UV_NO_CONFIG": "true",
    }
    with patch.dict(os.environ, env, clear=True):
        result = CliRunner().invoke(
            cli.app,
            ["-i"],
            input=(
                "Which manager does this project use? Then list installed Python packages.\nr\n"
                + next_choice
                + "\nexit\n"
            ),
        )
    assert result.exit_code == 0, (result.output, result.exception)
    assert listing in result.output and "not run" in result.output
    assert ran == ([probe, listing] if next_choice == "r" else [probe])
    assert ("sensei-fixture-pkg" in result.output) == (next_choice == "r")


def test_manual_sampler_selection_and_diagnostics_without_model(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from tests.eval import product_matrix

    def unexpected(*args: object, **kwargs: object) -> None:
        pytest.fail("Offline selection must not load config or call the provider")

    monkeypatch.setattr(product_matrix, "load_config", unexpected)
    monkeypatch.setattr(product_matrix, "propose_command", unexpected)
    assert product_matrix.main(["--case", "uv", "--case", "postgres", "--diagnose"]) == 0
    output = capsys.readouterr().out
    assert "uv:" in output and "postgres:" in output
    assert "python:" not in output and "question:" not in output


def test_live_sampler_mock_never_exposes_credential_or_model_prose(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from tests.eval import product_matrix

    monkeypatch.setattr(product_matrix, "load_config", lambda: AppConfig(model="openrouter/test"))
    monkeypatch.setenv("OPENROUTER_API_KEY", "synthetic-secret-credential-only")
    visited: list[str] = []

    def fake_model(prompt: str, *args: object) -> CommandSuggestion:
        visited.append(prompt)
        case = next(c for c in CASES if c.prompt == prompt)
        if case.name == "postgres":
            return CommandSuggestion(
                command=(
                    "docker run -e POSTGRES_PASSWORD=synthetic-secret-credential-only postgres:16"
                ),
                explanation="private model prose",
                reads_only=False,
            )
        return CommandSuggestion(
            command=None,
            explanation="private model prose",
            clarification="May I see synthetic-secret-credential-only?",
            reads_only=True,
        )

    monkeypatch.setattr(product_matrix, "propose_command", fake_model)
    code = product_matrix.main(["--case", "postgres", "--case", "question", "--live", "--diagnose"])
    text = capsys.readouterr().out
    assert len(visited) == 2 and code == 1
    assert "private model prose" not in text and "synthetic-secret-credential-only" not in text
    assert "Command omitted" in text and "clarification" in text


def test_diagnostics_show_only_known_fixture_tokens() -> None:
    from tests.eval.product_matrix import diagnostic

    case = next(c for c in CASES if c.name == "postgres")
    response = _suggest(
        "docker container run --detach --name pg-demo --env POSTGRES_PASSWORD "
        "--publish 127.0.0.1:5432:5432 --label arbitrary-model-value postgres:16",
        readonly=False,
    )
    view = diagnostic(case, response, synthetic_context())
    assert "docker container run --detach" in view and "--env POSTGRES_PASSWORD" in view
    assert "arbitrary-model-value" not in view and "[omitted]" in view
