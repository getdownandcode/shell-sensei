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


@pytest.mark.parametrize("alternate", ["grep -F 'ERROR' app.log", "tail -n 1 app.log"])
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
