"""Offline checks for the guarded CLI runner; no external calls or configured keys."""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path
from unittest.mock import Mock

import pytest

from shell_sensei import cli, llm
from shell_sensei.models import AppConfig, CommandSuggestion
from tests.eval import live_product_flow as live
from tests.eval.product_matrix import Case

pytestmark = pytest.mark.skipif(os.name != "posix", reason="POSIX fixtures")


def proposal(command: str) -> str:
    return CommandSuggestion(
        command=command, explanation="Synthetic test.", reads_only=True
    ).model_dump_json()


@pytest.fixture(autouse=True)
def synthetic_config(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(cli, "load_config", lambda *args: AppConfig(model="openrouter/test"))


@pytest.mark.parametrize("case", live.FLOWS, ids=lambda c: c.name)
def test_cli_and_tools(case: Case, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    if case == live.PROBE and not shutil.which("uv"):
        pytest.skip("uv is not installed")
    responses = [proposal(case.examples[0])]
    if case == live.PROBE:
        responses += [
            json.dumps(
                {"summary": "uv.lock found.", "next_command": json.loads(proposal("uv pip list"))}
            ),
            "The expected fixture package is installed.",
        ]
    wire = Mock(side_effect=responses)
    monkeypatch.setattr(llm, "_call_model", wire)
    assert live.check_flow(case, "openrouter/test", tmp_path) == "pass"
    assert wire.call_count == len(responses)
    for call in wire.call_args_list:
        assert str(tmp_path) not in repr(call)


@pytest.mark.parametrize(
    ("name", "literal"),
    [
        ("git-history", "git log -n 3 --oneline"),
        *(("search", command) for command in live.CASES_BY_NAME["search"].examples),
    ],
)
def test_vetted_alternate_literals_produce_only_fixture_matches(
    name: str, literal: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    if not shutil.which(literal.split()[0]):
        pytest.skip("fixture tool not installed")
    monkeypatch.setattr(llm, "_call_model", Mock(return_value=proposal(literal)))
    assert live.check_flow(live.CASES_BY_NAME[name], "openrouter/test", tmp_path) == "pass"


@pytest.mark.parametrize("alternate", ["grep -F ERROR 'app.log'", "tail -n 1 app.log"])
def test_unapproved_literals_never_execute(
    alternate: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(llm, "_call_model", Mock(return_value=proposal(alternate)))
    executor = Mock(side_effect=AssertionError("unexpected execution"))
    monkeypatch.setattr(live, "run_command", executor)
    assert live.check_flow(live.CASES_BY_NAME["search"], "openrouter/test", tmp_path).startswith(
        "review:"
    )
    executor.assert_not_called()


def test_fixture_without_rg_neither_advertises_nor_executes_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    original_which = shutil.which

    def which(cmd: str, mode: int = os.F_OK | os.X_OK, path: str | None = None) -> str | None:
        return None if cmd == "rg" else original_which(cmd, mode, path)

    monkeypatch.setattr(shutil, "which", which)
    wire = Mock(return_value=proposal("rg -F ERROR app.log"))
    monkeypatch.setattr(llm, "_call_model", wire)
    executor = Mock(side_effect=AssertionError("unavailable tool must not execute"))
    monkeypatch.setattr(live, "run_command", executor)
    assert (
        live.check_flow(live.CASES_BY_NAME["search"], "openrouter/test", tmp_path)
        == "fail:unavailable-tool"
    )
    executor.assert_not_called()
    wire.assert_called_once()
    messages = wire.call_args.args[1]
    payload = json.loads(messages[-1]["content"])
    assert "rg" not in payload["context"]["tools"]


def test_auth_failure_is_recorded_without_error_text(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    wire = Mock(side_effect=llm.LLMError("private diagnostic", kind="auth"))
    monkeypatch.setattr(llm, "_call_model", wire)
    assert (
        live.check_flow(live.CASES_BY_NAME["search"], "openrouter/test", tmp_path)
        == "provider:auth"
    )
    wire.assert_called_once()
