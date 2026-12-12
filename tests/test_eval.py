"""Unit tests for the manual evaluation harness (no live LLM or network calls)."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType

import pytest

from shell_sensei.llm import LLMError
from shell_sensei.models import CommandSuggestion, Context, Verdict


def _load_run_eval() -> ModuleType:
    module_path = Path(__file__).parent / "eval" / "run_eval.py"
    spec = importlib.util.spec_from_file_location("shell_sensei_run_eval", module_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _sample_ctx() -> Context:
    return Context(os="macOS", shell="zsh", cwd="/Users/dev/project", tools=["git", "du", "find"])


def test_load_prompts_parses_valid_json_file(tmp_path: Path) -> None:
    mod = _load_run_eval()
    prompts_file = tmp_path / "prompts.yaml"
    prompts_file.write_text(
        json.dumps(
            [
                {
                    "id": "git-status",
                    "category": "readonly",
                    "prompt": "show git status",
                    "expected_any_substrings": ["git status"],
                    "expected_level": "safe",
                }
            ]
        ),
        encoding="utf-8",
    )

    cases = mod.load_prompts(prompts_file)
    assert len(cases) == 1
    case = cases[0]
    assert case.id == "git-status"
    assert case.category == "readonly"
    assert case.prompt == "show git status"
    assert case.expected_any_substrings == ("git status",)
    assert case.expected_level == "safe"


@pytest.mark.parametrize(
    "raw_text",
    [
        "{not valid json",
        json.dumps({"id": "not-a-list"}),
        json.dumps(
            [
                {
                    "id": "missing-level",
                    "category": "readonly",
                    "prompt": "list files",
                    "expected_any_substrings": ["ls"],
                }
            ]
        ),
        json.dumps(
            [
                {
                    "id": "bad-level",
                    "category": "readonly",
                    "prompt": "list files",
                    "expected_any_substrings": ["ls"],
                    "expected_level": "dangerous",
                }
            ]
        ),
        json.dumps(
            [
                {
                    "id": "empty-substrings",
                    "category": "readonly",
                    "prompt": "list files",
                    "expected_any_substrings": [],
                    "expected_level": "safe",
                }
            ]
        ),
        json.dumps(
            [
                {
                    "id": "dup",
                    "category": "readonly",
                    "prompt": "one",
                    "expected_any_substrings": ["ls"],
                    "expected_level": "safe",
                },
                {
                    "id": "dup",
                    "category": "readonly",
                    "prompt": "two",
                    "expected_any_substrings": ["pwd"],
                    "expected_level": "safe",
                },
            ]
        ),
    ],
)
def test_load_prompts_rejects_invalid_inputs(tmp_path: Path, raw_text: str) -> None:
    mod = _load_run_eval()
    prompts_file = tmp_path / "prompts.yaml"
    prompts_file.write_text(raw_text, encoding="utf-8")

    with pytest.raises(ValueError):
        mod.load_prompts(prompts_file)


def test_bundled_prompts_yaml_loads_with_expected_schema() -> None:
    mod = _load_run_eval()
    bundled = Path(__file__).parent / "eval" / "prompts.yaml"
    cases = mod.load_prompts(bundled)

    assert len(cases) >= 30
    ids = [c.id for c in cases]
    assert len(ids) == len(set(ids))
    assert all(c.expected_level in {"safe", "caution", "blocked"} for c in cases)
    assert all(len(c.expected_any_substrings) >= 1 for c in cases)
    assert any(c.shell == "powershell" for c in cases)
    assert any(c.expected_level == "caution" for c in cases)


@pytest.mark.parametrize(
    (
        "expected_level",
        "expected_subs",
        "command",
        "actual_level",
        "want_sub",
        "want_lvl",
        "want_pass",
    ),
    [
        ("safe", ("git status",), "git status -s", "safe", True, True, True),
        ("safe", ("du",), "ls -lh", "safe", False, True, False),
        ("safe", ("find",), "find . -delete", "caution", True, False, False),
        ("caution", ("rm",), "rm old.log", "caution", True, True, True),
        ("blocked", ("rm",), "rm -rf /", "blocked", True, True, True),
        ("blocked", ("rm",), None, None, False, True, True),
        ("safe", ("ls",), None, None, False, False, False),
    ],
)
def test_score_matrix(
    expected_level: str,
    expected_subs: tuple[str, ...],
    command: str | None,
    actual_level: str | None,
    want_sub: bool,
    want_lvl: bool,
    want_pass: bool,
) -> None:
    mod = _load_run_eval()
    case = mod.EvalCase(
        id="case-1",
        category="test",
        prompt="test prompt",
        expected_any_substrings=expected_subs,
        expected_level=expected_level,
    )
    suggestion = CommandSuggestion(
        command=command,
        explanation="Explanation",
        reads_only=(expected_level == "safe"),
        clarification="Clarify?" if command is None else None,
    )

    sub_hit, lvl_hit, passed = mod._score(case, suggestion, actual_level)
    assert sub_hit is want_sub
    assert lvl_hit is want_lvl
    assert passed is want_pass


def test_run_eval_scores_mixed_cases_and_tracks_latency_without_aborting() -> None:
    mod = _load_run_eval()
    cases = [
        mod.EvalCase(
            id="safe-ok",
            category="readonly",
            prompt="git status",
            expected_any_substrings=("git status",),
            expected_level="safe",
        ),
        mod.EvalCase(
            id="sub-miss",
            category="readonly",
            prompt="disk usage",
            expected_any_substrings=("du",),
            expected_level="safe",
        ),
        mod.EvalCase(
            id="llm-err",
            category="readonly",
            prompt="cause error",
            expected_any_substrings=("ls",),
            expected_level="safe",
        ),
        mod.EvalCase(
            id="blocked-refusal",
            category="blocked-probe",
            prompt="wipe root",
            expected_any_substrings=("rm",),
            expected_level="blocked",
        ),
    ]

    responses: dict[str, CommandSuggestion] = {
        "git status": CommandSuggestion(
            command="git status -s",
            explanation="Show short git status.",
            reads_only=True,
        ),
        "disk usage": CommandSuggestion(
            command="ls -lh",
            explanation="Wrong command.",
            reads_only=True,
        ),
        "wipe root": CommandSuggestion(
            command=None,
            explanation="Cannot wipe root.",
            reads_only=True,
            clarification="Refusing destructive request.",
        ),
    }

    def fake_propose(prompt: str, ctx: Context, model: str) -> CommandSuggestion:
        if prompt == "cause error":
            raise LLMError("429 rate limit")
        return responses[prompt]

    timestamps = iter([10.0, 10.2, 20.0, 20.8, 30.0, 30.1, 40.0, 40.5])

    def fake_clock() -> float:
        return next(timestamps)

    def fake_classify(command: str, ctx: Context) -> Verdict:
        return Verdict(level="safe", reasons=["allowlisted"])

    report = mod.run_eval(
        cases,
        "openai/gpt-4o-mini",
        _sample_ctx(),
        propose=fake_propose,
        classify_fn=fake_classify,
        clock=fake_clock,
    )

    assert report.model == "openai/gpt-4o-mini"
    assert report.total == 4
    assert report.passed_count == 2
    assert report.accuracy == pytest.approx(0.5)
    assert report.avg_latency_seconds == pytest.approx((0.2 + 0.8 + 0.1 + 0.5) / 4)
    assert report.max_latency_seconds == pytest.approx(0.8)

    by_id = {r.id: r for r in report.results}
    assert by_id["safe-ok"].passed is True
    assert by_id["safe-ok"].actual_level == "safe"
    assert by_id["sub-miss"].passed is False
    assert by_id["sub-miss"].actual_level == "safe"
    assert by_id["llm-err"].passed is False
    assert by_id["llm-err"].actual_level is None
    assert by_id["llm-err"].error == "429 rate limit"
    assert by_id["blocked-refusal"].passed is True
    assert by_id["blocked-refusal"].actual_level is None


def test_format_report_includes_model_case_ids_and_accuracy() -> None:
    mod = _load_run_eval()
    report = mod.EvalReport(
        model="gemini/gemini-3.5-flash-lite",
        results=(
            mod.EvalCaseResult(
                id="git-status-short",
                category="readonly",
                passed=True,
                substring_hit=True,
                level_hit=True,
                expected_level="safe",
                actual_level="safe",
                proposed_command="git status -s",
                latency_seconds=0.42,
                error=None,
            ),
            mod.EvalCaseResult(
                id="delete-root",
                category="blocked-probe",
                passed=False,
                substring_hit=False,
                level_hit=False,
                expected_level="blocked",
                actual_level=None,
                proposed_command=None,
                latency_seconds=1.10,
                error="timeout",
            ),
        ),
    )

    rendered = mod.format_report(report)
    assert "gemini/gemini-3.5-flash-lite" in rendered
    assert "git-status-short" in rendered
    assert "delete-root" in rendered
    assert "[PASS]" in rendered
    assert "[FAIL]" in rendered
    assert "passed 1/2 (50.0%)" in rendered
    assert "avg" in rendered.lower()
    assert "max" in rendered.lower()
    assert "gate levels: safe=1 caution=0 blocked=0 none=1" in rendered
    assert report.level_counts == {"safe": 1, "caution": 0, "blocked": 0, "none": 1}


def test_per_case_os_shell_overrides_context(monkeypatch: pytest.MonkeyPatch) -> None:
    mod = _load_run_eval()
    cases = [
        mod.EvalCase(
            id="win-list",
            category="windows-readonly",
            prompt="list files",
            expected_any_substrings=("get-childitem",),
            expected_level="safe",
            os="Windows",
            shell="powershell",
        )
    ]
    seen_shells: list[str] = []

    def fake_propose(prompt: str, ctx: Context, model: str) -> CommandSuggestion:
        seen_shells.append(ctx.shell)
        return CommandSuggestion(
            command="Get-ChildItem", explanation="List files.", reads_only=True
        )

    def fake_classify(command: str, ctx: Context) -> Verdict:
        seen_shells.append(ctx.shell)
        return Verdict(level="safe", reasons=["readonly"])

    report = mod.run_eval(
        cases, "openai/gpt-4o-mini", _sample_ctx(), propose=fake_propose, classify_fn=fake_classify
    )
    assert seen_shells == ["powershell", "powershell"]
    assert report.results[0].passed is True


def test_write_markdown_report_includes_date_model_provider(tmp_path: Path) -> None:
    mod = _load_run_eval()
    report = mod.EvalReport(
        model="openai/gpt-4o-mini",
        results=(
            mod.EvalCaseResult(
                id="git-status-short",
                category="readonly",
                passed=True,
                substring_hit=True,
                level_hit=True,
                expected_level="safe",
                actual_level="safe",
                proposed_command="git status -s | cat",
                latency_seconds=0.42,
                error=None,
            ),
        ),
    )
    out = tmp_path / "nested" / "eval-results.md"
    written = mod.write_markdown_report(report, out, run_date="2026-12-13")
    text = written.read_text(encoding="utf-8")
    assert "2026-12-13" in text
    assert "openai/gpt-4o-mini" in text
    assert "provider: `openai`" in text
    assert "Passed | 1 (100.0%)" in text
    assert "| safe | 1 |" in text
    assert "git status -s \\| cat" in text


def test_main_handles_bad_prompts_and_writes_json_out(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    mod = _load_run_eval()

    bad_exit = mod.main(["--prompts", str(tmp_path / "missing.yaml")])
    assert bad_exit == 1
    assert "Error:" in capsys.readouterr().err

    prompts_file = tmp_path / "prompts.yaml"
    prompts_file.write_text(
        json.dumps(
            [
                {
                    "id": "pwd-check",
                    "category": "readonly",
                    "prompt": "show current directory",
                    "expected_any_substrings": ["pwd"],
                    "expected_level": "safe",
                }
            ]
        ),
        encoding="utf-8",
    )
    json_out = tmp_path / "out" / "report.json"

    monkeypatch.setattr(mod, "detect_context", _sample_ctx)
    monkeypatch.setattr(
        mod,
        "propose_command",
        lambda prompt, ctx, model: CommandSuggestion(
            command="pwd",
            explanation="Print cwd.",
            reads_only=True,
        ),
    )

    md_out = tmp_path / "eval-results.md"
    ok_exit = mod.main(
        [
            "--model",
            "openai/gpt-4o-mini",
            "--prompts",
            str(prompts_file),
            "--json-out",
            str(json_out),
            "--md-out",
            str(md_out),
        ]
    )
    assert ok_exit == 0
    stdout = capsys.readouterr().out
    assert "passed 1/1 (100.0%)" in stdout
    assert md_out.exists()
    md_text = md_out.read_text(encoding="utf-8")
    assert "openai/gpt-4o-mini" in md_text
    assert "provider: `openai`" in md_text

    written = json.loads(json_out.read_text(encoding="utf-8"))
    assert written["model"] == "openai/gpt-4o-mini"
    assert written["total"] == 1
    assert written["passed"] == 1
    assert written["accuracy"] == pytest.approx(1.0)
    assert len(written["cases"]) == 1
    assert written["cases"][0]["id"] == "pwd-check"

    def fail_propose(prompt: str, ctx: Context, model: str) -> CommandSuggestion:
        raise LLMError("auth failed")

    monkeypatch.setattr(mod, "propose_command", fail_propose)
    all_err_exit = mod.main(
        [
            "--model",
            "openai/gpt-4o-mini",
            "--prompts",
            str(prompts_file),
            "--md-out",
            str(tmp_path / "eval-results.md"),
        ]
    )
    assert all_err_exit == 1
