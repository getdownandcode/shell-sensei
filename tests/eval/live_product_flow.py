"""Opt-in live CLI flow checks. Run: uv run python -m tests.eval.live_product_flow --live

Real provider, interactive CLI, and executor; scripted human actions, not a terminal
emulator. Uses disposable data, exact literal execution permits, and no raw transcripts.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import tempfile
import venv
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

from typer.testing import CliRunner

from shell_sensei import cli, llm
from shell_sensei.config import ConfigError, load_config, resolve_model
from shell_sensei.executor import run_command
from shell_sensei.models import CommandSuggestion, Context, ExecutionResult
from tests.eval.product_matrix import CASES, Case, grade, synthetic_context

CASES_BY_NAME = {c.name: c for c in CASES}
PROBE = Case(
    "probe",
    "Which package manager does this project use? First list the current directory with "
    "ls -a to check for a lockfile, then offer to list the installed packages separately.",
    ("ls -a",),
)
FLOWS = (CASES_BY_NAME["git-history"], CASES_BY_NAME["search"], PROBE)


def prepare(folder: Path, case: Case) -> dict[str, str]:
    env = {"HOME": str(folder), "PATH": os.defpath, "LC_ALL": "C", "GIT_CONFIG_NOSYSTEM": "1"}
    if case.name == "git-history":
        env["GIT_CONFIG_GLOBAL"] = os.devnull

        def git(*args: str) -> None:
            subprocess.run(
                ["git", *args], cwd=folder, env=env, check=True, capture_output=True, timeout=10
            )

        git("init", "-q", "--template=")
        for n in (1, 2, 3, 4):
            git(
                "-c",
                "user.name=Fixture",
                "-c",
                "user.email=demo@example.invalid",
                "commit",
                "--allow-empty",
                "-m",
                f"fixture-{n}",
                "-q",
            )
    elif case.name == "search":
        (folder / "app.log").write_text("INFO normal\nERROR demo\n", encoding="utf-8")
        # Expose an optional installed rg binary, not its entire parent PATH.
        if rg := shutil.which("rg"):
            (folder / "bin").mkdir()
            (folder / "bin" / "rg").symlink_to(Path(rg).resolve())
            env["PATH"] += os.pathsep + str(folder / "bin")
    elif case == PROBE:
        uv = shutil.which("uv")
        if not uv:
            raise FileNotFoundError("uv")
        (folder / "uv.lock").write_text("version = 1\n", encoding="utf-8")
        envdir = folder / ".venv"
        venv.EnvBuilder(with_pip=False, symlinks=True).create(envdir)
        (site,) = envdir.glob("lib/python*/site-packages")
        info = site / "sensei_fixture-1.2.3.dist-info"
        info.mkdir()
        (info / "METADATA").write_text(
            "Metadata-Version: 2.1\nName: sensei-fixture\nVersion: 1.2.3\n", encoding="utf-8"
        )
        (envdir / "bin" / "uv").symlink_to(Path(uv).resolve())
        env.update(
            PATH=os.defpath + os.pathsep + str(envdir / "bin"),
            VIRTUAL_ENV=str(envdir),
            UV_OFFLINE="true",
            UV_NO_CONFIG="true",
            UV_PYTHON_DOWNLOADS="never",
            UV_CACHE_DIR=str(folder / ".cache"),
        )
    return env


def expected(case: Case, output: str) -> bool:
    lines = output.strip().splitlines()
    if case.name == "git-history":
        return [line.split(" ", 1)[-1] for line in lines] == ["fixture-4", "fixture-3", "fixture-2"]
    if case.name == "search":
        return lines == ["ERROR demo"]
    if case == PROBE:
        return "uv.lock" in lines
    return case.name == "uv" and any(line.split() == ["sensei-fixture", "1.2.3"] for line in lines)


def check_flow(case: Case, model: str, folder: Path) -> str:
    steps = (case, CASES_BY_NAME["uv"]) if case == PROBE else (case,)
    env = prepare(folder, case)
    ctx = synthetic_context()
    # The declared tools must match the isolated execution PATH.
    ctx.tools = [tool for tool in ctx.tools if shutil.which(tool, path=env["PATH"])]
    completed = 0
    permitted: str | None = None
    issued_run = False
    asked = False
    outcome = "fail:no-candidate"
    wire = llm._call_model
    present = cli._present_candidate

    def guarded_wire(model: str, messages: list[dict[str, str]]) -> str:
        nonlocal outcome
        try:
            return wire(model, messages)
        except llm.LLMError as exc:
            outcome = "provider:" + exc.kind
            raise

    def review(
        value: CommandSuggestion,
        context: Context,
        task: list[str],
        *,
        explain: bool,
        dry_run: bool,
        allow_follow_up: bool,
        from_summary: bool = False,
    ) -> cli._Candidate | None:
        nonlocal permitted, outcome
        if completed >= len(steps):
            outcome = "fail:unexpected-third-step"
            return None
        step = steps[completed]
        score = grade(step, value, context)
        if score != "pass" or value.command not in step.examples:
            outcome = score if score != "pass" else "review:literal-not-approved"
            return None
        candidate = present(
            value,
            context,
            task,
            explain=explain,
            dry_run=dry_run,
            allow_follow_up=allow_follow_up,
            from_summary=from_summary,
        )
        if candidate:
            # Use the known fixture literal, not the model string, for the eventual dispatch.
            permitted = step.examples[step.examples.index(value.command)]
        return candidate

    def choose(*, active: bool, pending: bool) -> str:
        nonlocal asked, issued_run
        if not asked:
            asked = True
            return case.prompt
        if active and permitted is not None and not issued_run:
            issued_run = True
            return "r"
        return "exit"

    def guarded_run(command: str, *, cwd: str, shell: str, stream: bool) -> ExecutionResult:
        nonlocal permitted, issued_run, completed, outcome
        if not issued_run or permitted is None or command != permitted or cwd != ctx.cwd:
            raise AssertionError("unapproved dispatch")
        fixed = permitted
        issued_run, permitted = False, None
        # Only fixed, reviewed commands execute; no provider key or shell profiles inherited.
        with patch.dict(os.environ, env, clear=True):
            result = run_command(
                fixed, cwd=str(folder), shell="sh", stream=False, timeout_seconds=5
            )
        if result.returncode or not expected(steps[completed], result.stdout):
            outcome = "fail:fixture-output"
            raise ValueError("fixture did not match")
        completed += 1
        outcome = "pass" if completed == len(steps) else "fail:no-follow-up"
        # A resolver may mention a local interpreter path on stderr. Never send that to the model.
        return result.model_copy(update={"stderr": "", "combined_output": result.stdout})

    with ExitStack() as stack:
        for obj, attr, implementation in (
            (cli, "detect_context", lambda: ctx),
            (llm, "_call_model", guarded_wire),
            (cli, "_present_candidate", review),
            (cli, "read_interactive_input", choose),
            (cli, "run_command", guarded_run),
            (cli, "copy_command", lambda *args: False),
        ):
            stack.enter_context(patch.object(obj, attr, implementation))
        args = ["-i", "--model", model] + ([] if case == PROBE else ["--raw"])
        # Let the product's caution prompt read a separate explicit yes if it needs one.
        result = CliRunner().invoke(cli.app, args, input="y\ny\n", color=False)
    if result.exit_code and not outcome.startswith(("provider:", "fail:fixture-output")):
        return "fail:cli"
    return outcome


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true", help="Use the configured provider")
    if not parser.parse_args().live:
        print("No calls made. Pass --live to run three synthetic CLI flows.")
        return 0
    try:
        model = resolve_model(None, load_config())
    except (ValueError, ConfigError):
        model = None
    if not model or os.name != "posix":
        print("Requires a configured model and a POSIX shell.")
        return 2
    passed = 0
    for case in FLOWS:
        with tempfile.TemporaryDirectory(prefix="sensei-flow-") as folder:
            try:
                result = check_flow(case, model.model, Path(folder))
            except (OSError, subprocess.SubprocessError):
                result = "blocked:fixture"
        print(f"{case.name}: {result}", flush=True)
        passed += result == "pass"
        if result.startswith("provider:"):
            break
    return int(passed != len(FLOWS))


if __name__ == "__main__":
    raise SystemExit(main())
