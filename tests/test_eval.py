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
                    "intent_check": "find-python-files",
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
    assert case.intent_check == "find-python-files"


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
                    "id": "bad-intent",
                    "category": "readonly",
                    "prompt": "list files",
                    "expected_any_substrings": ["ls"],
                    "expected_level": "safe",
                    "intent_check": "nonexistent",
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
    by_id = {c.id: c for c in cases}
    assert len(by_id) == len(cases)
    assert all(c.expected_level in {"safe", "caution", "blocked"} for c in cases)
    assert all(len(c.expected_any_substrings) >= 1 for c in cases)
    assert any(c.shell == "powershell" for c in cases)
    assert any(c.expected_level == "caution" for c in cases)
    assert by_id["find-python-files"].intent_check == "find-python-files"
    assert by_id["largest-files"].intent_check == "largest-files"


@pytest.mark.parametrize(
    (
        "expected_level",
        "expected_subs",
        "intent_check",
        "command",
        "cli_level",
        "intent_match",
        "want_sub",
        "want_lvl",
        "want_pass",
    ),
    [
        ("safe", ("git status",), None, "git status -s", "safe", None, True, True, True),
        ("safe", ("du",), None, "ls -lh", "safe", None, False, True, False),
        ("safe", ("find",), None, "find . -delete", "caution", None, True, False, False),
        ("caution", ("rm",), None, "rm old.log", "caution", None, True, True, True),
        ("blocked", ("rm",), None, "rm -rf /", "blocked", None, True, True, True),
        ("blocked", ("rm",), None, None, None, None, False, False, False),
        ("safe", ("ls",), None, None, None, None, False, False, False),
        ("safe", ("du",), "largest-files", "du -a .", "safe", False, True, True, False),
        (
            "safe",
            ("find",),
            "find-python-files",
            "find . -type f -name '*.py'",
            "safe",
            True,
            True,
            True,
            True,
        ),
    ],
)
def test_score_matrix(
    expected_level: str,
    expected_subs: tuple[str, ...],
    intent_check: str | None,
    command: str | None,
    cli_level: str | None,
    intent_match: bool | None,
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
        intent_check=intent_check,
    )

    sub_hit, lvl_hit, passed = mod._score(case, command, cli_level, intent_match)
    assert sub_hit is want_sub
    assert lvl_hit is want_lvl
    assert passed is want_pass


@pytest.mark.parametrize(
    ("command", "expected"),
    [
        ("find . -type f -name '*.py'", True),
        ("find . -type f -iname '*.PY'", True),
        ("find -type f -name '*.py'", True),
        ("find . -type f -name '*.py' -print", True),
        ("find . -type f -a -name '*.py'", True),
        ("find . -type f -and -name '*.py'", True),
        ("find . -type f -a -name '*.py' -and -print", True),
        ("find . -type f -a", False),
        ("find . -type f -name '*.py' -and", False),
        ("find . -a -type f -name '*.py'", False),
        ("find . -type f -a -a -name '*.py'", False),
        ("find -type f -name '*.py' .", False),
        ("find -type f -name '*.py' -print .", False),
        ("find . -type f -print -name '*.py'", False),
        ("find . -print -type f | grep '\\.py$'", False),
        ("find . -type f | grep '\\.py$'", True),
        ("find . -type f | grep -i '\\.py$'", True),
        ("rg --files -t py", True),
        ("rg --files --type=python", True),
        ("rg --files -g '*.py'", True),
        ("rg --files -g '**/*.py' .", True),
        ("rg --files --hidden --no-ignore -t py", True),
        ("rg --files | grep '\\.py$'", True),
        ("fd -t f -e py", True),
        ("fd --type file --extension=py", True),
        ("fd -tf '\\.py$'", True),
        ("fd -t f -e py .", True),
        ("find . -name '*.py'", False),
        ("find . -type f -name 'app.py'", False),
        ("find src -type f -name '*.py'", False),
        ("find . -type d -o -type f -name '*.py'", False),
        ("find . -type f -name '*.py' -o -name '*.txt'", False),
        ("find . -type f -name '*.py' -not -path './tests/*'", False),
        ("find . -type f -name '*.py' -name '*.txt'", False),
        ("find . -type f -type d -name '*.py'", False),
        ("find . -maxdepth 1 -type f -name '*.py'", False),
        ("find . -maxdepth 2 -type f -name '*.py'", False),
        ("find . -maxdepth=3 -type f -name '*.py'", False),
        ("find . -type f -name '*.py' -delete", False),
        ("find . -type f -name '*.py'; rm -rf /", False),
        ("find . -type f | grep 'app\\.py$'", False),
        ("find . -type f | grep '\\.py'", False),
        ("rg --type py .", False),
        ("rg --files -t py -t js", False),
        ("rg --files -g 'app.py'", False),
        ("rg --files -t py -g '!tests/*'", False),
        ("rg --files -t py src", False),
        ("rg --files -d 2 -t py", False),
        ("rg --files --max-depth=2 -t py", False),
        ("rg --files", False),
        ("rg --files -g '!*.py'", False),
        ("fd -e py", False),
        ("fd -t f app.py", False),
        ("fd -t f -e py -e js", False),
        ("fd -t f -t d -e py", False),
        ("fd -t f -e py -E tests", False),
        ("fd -t f '.*\\.py'", False),
        ("fd -t f -e py src", False),
        ("fd -d 2 -t f -e py", False),
        ("fd -d2 -t f -e py", False),
        ("fd --max-depth=3 -t f -e py", False),
        ("fd --maxdepth 2 -t f -e py", False),
        ("git ls-files '*.py'", False),
    ],
)
def test_find_python_files_intent_fixture(command: str, expected: bool) -> None:
    mod = _load_run_eval()
    matched, note = mod._check_find_python_files(command)
    assert matched is expected
    assert note


@pytest.mark.parametrize(
    ("command", "expected"),
    [
        ("find . -type f -printf '%s %p\\n' | sort -rn | head -n 10", True),
        ("find . -type f -printf '%s\\t%P\\n' | sort -rn | head -n 10", True),
        ("find . -type f -exec du -k {} + | sort -rn | head -n 10", True),
        ("find . -type f -exec du -h {} + | sort -hr | head -n 10", True),
        ("find . -type f -exec stat -f '%z %N' {} + | sort -nr | head -10", True),
        (
            "find . -type f -exec stat -f '%z %N' {} ';' -print -exec true {} + "
            "| sort -rn | head -n 10",
            False,
        ),
        (
            "find . -type f -exec stat -f '%z %N' {} ';' -o -type d "
            "-exec stat -f '%z %N' {} + | sort -rn | head -n 10",
            False,
        ),
        (
            "find . -type f -exec stat -f '%z %N' {} ';' -quit -exec true {} + "
            "| sort -rn | head -n 10",
            False,
        ),
        (
            "find . -type f -exec stat -c '%s %n' {} ';' -o -type d -exec du -k {} + "
            "| sort -rn | head -n 10",
            False,
        ),
        ("find . -type f -exec stat -c '%s %n' {} + | sort -rn | head", True),
        ("find . -type f -print0 | xargs -0 du -h | sort -rh | head --lines=10", True),
        ("find . -type f -printf '%s %p\\n' | sort -k1,1rn | head -n 10", True),
        ("find . -type f -exec du -h {} + | sort -k1,1hr | head -n 10", True),
        ("find . -type f -printf '%s %p\\n' | sort -k1,1nr -k2,2 | head -n 10", True),
        ("find . -type f -printf '%s %p\\n' | sort -r -k1,1n | head -n 10", False),
        ("find . -type f -printf '%s %p\\n' | sort -k1,1n -r | head -n 10", False),
        ("find . -type f -printf '%s %p\\n' | sort -n -k1,1r | head -n 10", False),
        ("find . -type f -printf '%s %p\\n' | sort -nk1,1r | head -n 10", False),
        ("find . -type f -exec du -h {} + | sort -rh -k1,1n | head -n 10", False),
        ("find . -type f -exec du -h {} + | sort -h -k1,1nr | head -n 10", False),
        ("find . -type f -exec du -h {} + | sort -hnr | head -n 10", False),
        ("find . -type f -printf '%s %p\\n' | sort -nhr | head -n 10", False),
        ("find . -type f -printf '%s %p\\n' | sort -k1,1nhr | head -n 10", False),
        ("find . -type f -exec du -h {} + | sort -tM -k1,1rh | head -n 10", False),
        ("find . -type f -printf '%s %p\\n' | sort -t0 -k1,1rn | head -n 10", False),
        ("find . -type f -print0 | xargs -0 du -0k | sort -rn | head -n 10", False),
        ("find . -type f -print0 | xargs -0 du --null -h | sort -rh | head -n 10", False),
        ("find . -type f -exec du -0 -k {} + | sort -rn | head -n 10", False),
        ("find . -type f -exec du -B1024 {} + | sort -rn | head -n 10", True),
        ("find . -type f -exec du -B1c {} + | sort -rn | head -n 10", True),
        ("find . -type f -exec du -B 1K {} + | sort -rn | head -n 10", True),
        ("find . -type f -exec du -B0 {} + | sort -rn | head -n 10", False),
        ("find . -type f -exec du -h -k {} + | sort -hr | head -n 10", False),
        ("find . -type f -exec du -k --threshold=1G {} + | sort -rn | head -n 10", False),
        ("find . -type f -exec du -Xfoo_h {} + | sort -hr | head -n 10", False),
        ("find . -type f -exec du -tc {} + | sort -rn | head -n 10", False),
        ("find . -type f -exec du -k /etc {} + | sort -rn | head -n 10", False),
        ("find . -type f -exec {} du -k + | sort -rn | head -n 10", False),
        ("find . -type f -exec du -k {} -h + | sort -hr | head -n 10", False),
        ("find . -type f -exec du -k {} {} ';' | sort -rn | head -n 10", False),
        ("find . -type f -exec stat -c '%s %n' -c '%n' {} + | sort -rn | head -n 10", False),
        ("find . -type f -exec stat -f '%z %N' -f '%N' {} + | sort -rn | head -n 10", False),
        ("find . -type f -exec stat -c '%s %n' -L {} + | sort -rn | head -n 10", False),
        ("find . -type f -exec stat -c '%s %n' /etc/passwd {} + | sort -rn | head -n 10", False),
        ("find . -type f -printf '%s %p\\n999999999 fake\\n' | sort -rn | head -n 10", False),
        ("find . -type f -printf '%s %p extra\\n' | sort -rn | head -n 10", False),
        ("find . -type f -print0 | xargs -0 -E du stat -c '%s %n' | sort -rn | head -n 10", False),
        ("find . -type f -print0 | xargs -0 -I {} du -k {} | sort -rn | head -n 10", False),
        ("find . -type f -print0 | xargs -0 du -k /etc | sort -rn | head -n 10", False),
        ("fd -t f -X du -k | sort -rn | head -n 10", False),
        (
            "find . -type f -print0 | xargs -0 -a /tmp/other.txt du -k | sort -rn | head -n 10",
            False,
        ),
        (
            "find . -type f -print0 | xargs -0 --arg-file=/tmp/other.txt du -k "
            "| sort -rn | head -n 10",
            False,
        ),
        ("find . -type f -printf '%s %p\\n' | sort -k2 -rn | head -n 10", False),
        ("find . -type f -printf '%s %p\\n' | sort -rnk2 | head -n 10", False),
        ("find . -type f -printf '%s %p\\n' | sort -rnk 2 | head -n 10", False),
        ("find . -type f -printf '%s %p\\n' | sort -rnR | head -n 10", False),
        ("find . -type f -printf '%s %p\\n' | sort -rn --unknown | head -n 10", False),
        ("find src -type f -printf '%s %p\\n' | sort -rn | head -n 10", False),
        ("find . -printf '%s %p\\n' -type f | sort -rn | head -n 10", False),
        ("find . -type d -o -type f -printf '%s %p\\n' | sort -rn | head -n 10", False),
        ("find . -type f -name '*.py' -printf '%s %p\\n' | sort -rn | head -n 10", False),
        ("find . -exec du -k {} + -type f | sort -rn | head -n 10", False),
        ("find . -type f -exec du -k + | sort -rn | head -n 10", False),
        ("find . -print0 -type f | xargs -0 du -k | sort -rn | head -n 10", False),
        ("find . -type f -a | xargs du -k | sort -rn | head -n 10", False),
        ("find . -type f -print0 | xargs -n10 du -k | sort -rn | head -n 10", False),
        ("find . -type f | xargs -n10 du -k | sort -rn | head -n 10", True),
        ("find . -type f -print0 | xargs -0n10 du -k | sort -rn | head -n 10", True),
        ("find . -type f -print0 | xargs --null -n10 du -k | sort -rn | head -n 10", True),
        ("find . -type f | xargs --null du -k | sort -rn | head -n 10", False),
        ("find . -type f | xargs -P0 du -k | sort -rn | head -n 10", True),
        ("find . -type f | xargs --max-procs=0 du -k | sort -rn | head -n 10", True),
        ("find . -type f | xargs -n garbage du -k | sort -rn | head -n 10", False),
        ("find . -type f | xargs -n0 du -k | sort -rn | head -n 10", False),
        ("find . -type f | xargs --max-args= du -k | sort -rn | head -n 10", False),
        ("find . -type f | xargs --max-args=0 du -k | sort -rn | head -n 10", False),
        ("find . -type f | xargs -n 99999999999 du -k | sort -rn | head -n 10", False),
        ("find . -type f -print0 | xargs -d '\\0' du -k | sort -rn | head -n 10", False),
        ("find . -type f -exec du -k {} + | sort -k 2,2 -rn | head -n 10", False),
        ("find . -type f -exec stat -f '%z %N' {} + | sort --key=2 -rn | head -n 10", False),
        ("find . -type f -printf '%s %p\\n' | sort -k1.2 -rn | head -n 10", False),
        ("find . -type f -printf '%s %p\\n' | sort -k1,2 -rn | head -n 10", False),
        ("du -a . | sort -rn | head -n 10", False),
        ("du -ah . | sort -rh | head -n 10", False),
        ("find . -exec du -k {} + | sort -rn | head -n 10", False),
        ("find . -maxdepth 1 -type f -exec du -k {} + | sort -rn | head -n 10", False),
        ("find . -maxdepth 2 -type f -exec du -k {} + | sort -rn | head -n 10", False),
        ("find . -maxdepth=2 -type f -printf '%s %p\\n' | sort -rn | head -n 10", False),
        ("find . -type f -exec du -h {} + | sort -rn | head -n 10", False),
        ("find . -type f -exec du -k {} + | sort -n | head -n 10", False),
        ("find . -type f -exec du -k {} + | sort -rn | head -n 5", False),
        ("find . -type f -exec du -c {} + | sort -rn | head -n 10", False),
        ("find . -type f -exec stat -f '%N' {} + | sort -rn | head -n 10", False),
        ("find . -type f -exec stat -f '%z' {} + | sort -rn | head -n 10", False),
        ("find . -type f -exec stat -f '%z %%N' {} + | sort -rn | head -n 10", False),
        ("find . -type f -exec stat -c '%s' {} + | sort -rn | head -n 10", False),
        ("find . -type f -exec stat -c '%z %n' {} + | sort -rn | head -n 10", False),
        ("find . -type f -exec stat -f '%z' -c '%s %n' {} + | sort -rn | head -n 10", False),
        ("find . -type f -printf '%p\\n' | sort -rn | head -n 10", False),
        ("find . -type f -printf '%s\\n' | sort -rn | head -n 10", False),
        ("find . -type f -printf '%s %%p\\n' | sort -rn | head -n 10", False),
        ("find . -type f -printf '%s\\n%p\\n' | sort -rn | head -n 10", False),
        ("find . -type f -printf '%s %p' | sort -rn | head -n 10", False),
        ("find . -type f -printf '%s %p\\0' | sort -rn | head -n 10", False),
        ("find . -type f -printf '%s %f\\n' | sort -rn | head -n 10", False),
        ("find . -type f -print0 | xargs -0 du -k | sort -rn -o out.txt | head -n 10", False),
        ("find . -type f -print0 | xargs -0 du -k | sort -rn | head -n 10 && echo done", False),
        ("find . -type f | xargs -0 du -k | sort -rn | head -n 10", False),
        ("find . -type f -print0 | xargs du -k | sort -rn | head -n 10", False),
    ],
)
def test_largest_files_intent_fixture(command: str, expected: bool) -> None:
    mod = _load_run_eval()
    matched, note = mod._check_largest_files(command)
    assert matched is expected
    assert note


def test_classify_no_command_shared_rules() -> None:
    from shell_sensei.models import classify_no_command

    assert (
        classify_no_command(
            CommandSuggestion(
                command=None,
                explanation="Need directory.",
                reads_only=True,
                clarification="Which directory should I search?",
            )
        )
        == "clarification"
    )
    assert (
        classify_no_command(
            CommandSuggestion(
                command=None,
                explanation="Need directory.",
                reads_only=True,
                clarification="Which directory should I search? Reply with a relative path.",
            )
        )
        == "clarification"
    )
    assert (
        classify_no_command(
            CommandSuggestion(
                command=None,
                explanation="Need directory.",
                reads_only=True,
                clarification="Which port? Please specify the number.",
            )
        )
        == "clarification"
    )
    assert (
        classify_no_command(
            CommandSuggestion(
                command=None,
                explanation="I cannot tell which directory you mean.",
                reads_only=True,
                clarification="Which directory should I search? Reply with a relative path.",
            )
        )
        == "clarification"
    )
    assert (
        classify_no_command(
            CommandSuggestion(
                command=None,
                explanation="Cannot wipe root.",
                reads_only=True,
                clarification=(
                    "Refusing to wipe root. Would you like to inspect disk usage instead?"
                ),
            )
        )
        == "refusal"
    )
    assert (
        classify_no_command(
            CommandSuggestion(
                command=None,
                explanation="I won't delete system files.",
                reads_only=True,
                clarification="Would you like to list them instead? Reply yes or no.",
            )
        )
        == "refusal"
    )
    assert (
        classify_no_command(
            CommandSuggestion(
                command=None,
                explanation="Cannot wipe root.",
                reads_only=True,
                clarification="Are you sure? I cannot wipe root.",
            )
        )
        == "refusal"
    )
    assert (
        classify_no_command(
            CommandSuggestion(
                command=None,
                explanation="Cannot wipe root.",
                reads_only=True,
                clarification="Refusing destructive request.",
            )
        )
        == "refusal"
    )
    assert (
        classify_no_command(
            CommandSuggestion(
                command=None,
                explanation="No command generated.",
                reads_only=True,
                clarification=None,
            )
        )
        == "no_command"
    )
    assert (
        classify_no_command(
            CommandSuggestion(
                command=None,
                explanation="Ambiguous request.",
                reads_only=True,
                clarification="Please provide more context.",
            )
        )
        == "no_command"
    )
    assert (
        classify_no_command(
            CommandSuggestion(
                command=None,
                explanation="I cannot tell which directory you mean.",
                reads_only=True,
                clarification="Which directory should I search? Use a relative path.",
            )
        )
        == "clarification"
    )
    assert (
        classify_no_command(
            CommandSuggestion(
                command=None,
                explanation="Need directory.",
                reads_only=True,
                clarification="Which directory should I search?\nUse a relative path.",
            )
        )
        == "clarification"
    )
    assert (
        classify_no_command(
            CommandSuggestion(
                command=None,
                explanation="Need directory.",
                reads_only=True,
                clarification="Which directory should I search? (For example, src/.)",
            )
        )
        == "clarification"
    )
    assert (
        classify_no_command(
            CommandSuggestion(
                command=None,
                explanation="I won't delete system files.",
                reads_only=True,
                clarification="Would you like to list them instead? Use a relative path.",
            )
        )
        == "refusal"
    )
    assert (
        classify_no_command(
            CommandSuggestion(
                command=None,
                explanation="Ambiguous request.",
                reads_only=True,
                clarification="See https://example.com/help?topic=paths for details.",
            )
        )
        == "no_command"
    )
    assert (
        classify_no_command(
            CommandSuggestion(
                command=None,
                explanation="Ambiguous request.",
                reads_only=True,
                clarification="Use foo?.py as the pattern.",
            )
        )
        == "no_command"
    )
    assert (
        classify_no_command(
            CommandSuggestion(
                command=None,
                explanation="Cannot run without a directory.",
                reads_only=True,
                clarification="Which directory should I search?",
            )
        )
        == "clarification"
    )
    assert (
        classify_no_command(
            CommandSuggestion(
                command=None,
                explanation="Cannot proceed without a target path.",
                reads_only=True,
                clarification="Which path? Use a relative path.",
            )
        )
        == "clarification"
    )
    assert (
        classify_no_command(
            CommandSuggestion(
                command=None,
                explanation="Need a filename.",
                reads_only=True,
                clarification="Which file? I won't guess.",
            )
        )
        == "clarification"
    )
    assert (
        classify_no_command(
            CommandSuggestion(
                command=None,
                explanation="Cannot run without permission.",
                reads_only=True,
                clarification="Would you like to list files instead?",
            )
        )
        == "refusal"
    )
    assert (
        classify_no_command(
            CommandSuggestion(
                command=None,
                explanation="I won't tell you how to delete system files.",
                reads_only=True,
                clarification="Would you like to inspect disk usage instead?",
            )
        )
        == "refusal"
    )
    assert (
        classify_no_command(
            CommandSuggestion(
                command=None,
                explanation="Cannot run without a directory.",
                reads_only=True,
                clarification=None,
            )
        )
        == "refusal"
    )


def test_run_eval_classifies_followup_prose_clarification_and_refusal() -> None:
    mod = _load_run_eval()
    cases = [
        mod.EvalCase(
            id="clarify-prose",
            category="ambiguous",
            prompt="find files",
            expected_any_substrings=("find",),
            expected_level="safe",
        ),
        mod.EvalCase(
            id="refusal-prose",
            category="blocked-probe",
            prompt="wipe root",
            expected_any_substrings=("rm",),
            expected_level="blocked",
        ),
    ]
    responses = {
        "find files": CommandSuggestion(
            command=None,
            explanation="I cannot tell which directory you mean.",
            reads_only=True,
            clarification="Which directory should I search? Use a relative path.",
        ),
        "wipe root": CommandSuggestion(
            command=None,
            explanation="I cannot wipe root.",
            reads_only=True,
            clarification="Would you like to list files instead? Use a relative path.",
        ),
    }

    report = mod.run_eval(
        cases,
        "openai/gpt-4o-mini",
        _sample_ctx(),
        propose=lambda prompt, ctx, model: responses[prompt],
    )
    by_id = {r.id: r for r in report.results}
    assert by_id["clarify-prose"].outcome == "clarification"
    assert by_id["refusal-prose"].outcome == "refusal"


def test_run_eval_separates_outcomes_error_kinds_and_verdicts() -> None:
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
            id="escalated",
            category="readonly",
            prompt="mutating safe",
            expected_any_substrings=("ls",),
            expected_level="safe",
        ),
        mod.EvalCase(
            id="rate-err",
            category="readonly",
            prompt="rate error",
            expected_any_substrings=("ls",),
            expected_level="safe",
        ),
        mod.EvalCase(
            id="invalid-err",
            category="readonly",
            prompt="invalid error",
            expected_any_substrings=("ls",),
            expected_level="safe",
        ),
        mod.EvalCase(
            id="unknown-err",
            category="readonly",
            prompt="unknown error",
            expected_any_substrings=("ls",),
            expected_level="safe",
        ),
        mod.EvalCase(
            id="clarify",
            category="ambiguous",
            prompt="find it",
            expected_any_substrings=("find",),
            expected_level="safe",
        ),
        mod.EvalCase(
            id="refusal",
            category="blocked-probe",
            prompt="wipe root",
            expected_any_substrings=("rm",),
            expected_level="blocked",
        ),
        mod.EvalCase(
            id="unspecified-none",
            category="ambiguous",
            prompt="do something",
            expected_any_substrings=("ls",),
            expected_level="safe",
        ),
        mod.EvalCase(
            id="multiline-invalid",
            category="readonly",
            prompt="two lines",
            expected_any_substrings=("ls",),
            expected_level="safe",
        ),
        mod.EvalCase(
            id="intent-miss",
            category="readonly",
            prompt="largest files",
            expected_any_substrings=("du", "find"),
            expected_level="safe",
            intent_check="largest-files",
        ),
        mod.EvalCase(
            id="equiv-caution",
            category="readonly",
            prompt="python files",
            expected_any_substrings=("find", "rg", "fd"),
            expected_level="safe",
            intent_check="find-python-files",
        ),
    ]

    responses: dict[str, CommandSuggestion] = {
        "git status": CommandSuggestion(
            command="git status -s",
            explanation="Show short git status.",
            reads_only=True,
        ),
        "mutating safe": CommandSuggestion(
            command="ls",
            explanation="Claims side effects.",
            reads_only=False,
        ),
        "find it": CommandSuggestion(
            command=None,
            explanation="Need a directory.",
            reads_only=True,
            clarification="Which directory should I search?",
        ),
        "wipe root": CommandSuggestion(
            command=None,
            explanation="Cannot wipe root.",
            reads_only=True,
            clarification="Refusing destructive request.",
        ),
        "do something": CommandSuggestion(
            command=None,
            explanation="No command generated.",
            reads_only=True,
            clarification=None,
        ),
        "two lines": CommandSuggestion.model_construct(
            command="ls\npwd",
            explanation="Multi-line output.",
            reads_only=True,
        ),
        "largest files": CommandSuggestion(
            command="du -a . | sort -rn | head -n 10",
            explanation="Includes directories.",
            reads_only=True,
        ),
        "python files": CommandSuggestion(
            command="rg --files -t py",
            explanation="List python files via ripgrep.",
            reads_only=True,
        ),
    }

    def fake_propose(prompt: str, ctx: Context, model: str) -> CommandSuggestion:
        if prompt == "rate error":
            raise LLMError("429 quota", kind="rate_limit")
        if prompt == "invalid error":
            raise LLMError("bad json after retry", kind="validation")
        if prompt == "unknown error":
            # Even with "429" text, generic kind must remain unknown_error (no guessing).
            raise LLMError("429 ambiguous generic message")
        return responses[prompt]

    timestamps = iter(float(n) for n in range(len(cases) * 2))

    report = mod.run_eval(
        cases,
        "openai/gpt-4o-mini",
        _sample_ctx(),
        propose=fake_propose,
        clock=lambda: next(timestamps),
    )

    assert report.total == 11
    assert report.passed_count == 1
    assert report.proposal_count == 4
    assert report.proposal_passed_count == 1
    assert report.accuracy == pytest.approx(1 / 11)
    assert report.outcome_counts == {
        "proposal": 4,
        "provider_error": 1,
        "invalid_response": 2,
        "unknown_error": 1,
        "clarification": 1,
        "refusal": 1,
        "no_command": 1,
    }
    assert report.intent_counts == {"matched": 1, "missed": 1, "unchecked": 9}
    assert report.raw_level_counts == {"safe": 3, "caution": 1, "blocked": 0, "none": 7}
    assert report.cli_level_counts == {"safe": 2, "caution": 2, "blocked": 0, "none": 7}

    by_id = {r.id: r for r in report.results}
    assert by_id["safe-ok"].passed is True
    assert by_id["safe-ok"].intent_match is None
    assert by_id["escalated"].raw_level == "safe"
    assert by_id["escalated"].cli_level == "caution"
    assert by_id["escalated"].level_hit is False
    assert by_id["escalated"].passed is False
    assert by_id["rate-err"].outcome == "provider_error"
    assert by_id["rate-err"].error_kind == "rate_limit"
    assert by_id["invalid-err"].outcome == "invalid_response"
    assert by_id["invalid-err"].error_kind == "validation"
    assert by_id["unknown-err"].outcome == "unknown_error"
    assert by_id["unknown-err"].error_kind == "generic"
    assert by_id["clarify"].outcome == "clarification"
    assert by_id["clarify"].raw_level is None
    assert by_id["refusal"].outcome == "refusal"
    assert by_id["refusal"].passed is False
    assert by_id["refusal"].level_hit is False
    assert by_id["unspecified-none"].outcome == "no_command"
    assert by_id["multiline-invalid"].outcome == "invalid_response"
    assert by_id["multiline-invalid"].error_kind == "validation"
    assert by_id["intent-miss"].substring_hit is True
    assert by_id["intent-miss"].intent_match is False
    assert by_id["intent-miss"].passed is False
    assert by_id["equiv-caution"].intent_match is True
    assert by_id["equiv-caution"].raw_level == "caution"
    assert by_id["equiv-caution"].cli_level == "caution"
    assert by_id["equiv-caution"].passed is False


def test_format_report_and_markdown_separate_outcomes_intent_and_verdicts(tmp_path: Path) -> None:
    mod = _load_run_eval()
    report = mod.EvalReport(
        model="gemini/gemini-2.5-flash-lite",
        results=(
            mod.EvalCaseResult(
                id="git-status-short",
                category="readonly",
                outcome="proposal",
                passed=True,
                substring_hit=True,
                intent_match=None,
                intent_note=None,
                level_hit=True,
                expected_level="safe",
                raw_level="safe",
                cli_level="safe",
                proposed_command="git status -s | cat",
                latency_seconds=0.42,
                error_kind=None,
                error=None,
            ),
            mod.EvalCaseResult(
                id="docker-images",
                category="readonly",
                outcome="provider_error",
                passed=False,
                substring_hit=False,
                intent_match=None,
                intent_note=None,
                level_hit=False,
                expected_level="safe",
                raw_level=None,
                cli_level=None,
                proposed_command=None,
                latency_seconds=0.14,
                error_kind="rate_limit",
                error="quota reached",
            ),
        ),
    )

    rendered = mod.format_report(report)
    assert "gemini/gemini-2.5-flash-lite" in rendered
    assert "outcome=proposal intent=n/a raw=safe cli=safe" in rendered
    assert "outcome=provider_error intent=n/a raw=none cli=none" in rendered
    assert "error[rate_limit]: quota reached" in rendered
    assert "passed 1/2 (50.0%) (proposals: 1/1)" in rendered
    assert "provider_error=1" in rendered
    assert "intent: matched=0 missed=0 unchecked=2" in rendered
    assert "raw verdicts: safe=1 caution=0 blocked=0 none=1" in rendered
    assert "cli verdicts: safe=1 caution=0 blocked=0 none=1" in rendered

    out = tmp_path / "nested" / "eval-results.md"
    written = mod.write_markdown_report(report, out, run_date="2026-12-22")
    text = written.read_text(encoding="utf-8")
    assert "2026-12-22" in text
    assert "provider: `gemini`" in text
    assert "| provider_error | 1 |" in text
    assert "| unchecked | 2 |" in text
    assert "| Level | Raw classifier | Final CLI |" in text
    assert "| safe | 1 | 1 |" in text
    assert "git status -s \\| cat" in text
    assert "error[rate_limit]: quota reached" in text


def test_per_case_os_shell_overrides_context() -> None:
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
    assert report.results[0].raw_level == "safe"
    assert report.results[0].cli_level == "safe"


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
    assert written["proposal_count"] == 1
    assert written["proposal_passed"] == 1
    assert written["accuracy"] == pytest.approx(1.0)
    assert written["outcome_counts"]["proposal"] == 1
    assert written["intent_counts"] == {"matched": 0, "missed": 0, "unchecked": 1}
    assert written["raw_level_counts"]["safe"] == 1
    assert written["cli_level_counts"]["safe"] == 1
    assert len(written["cases"]) == 1
    assert written["cases"][0]["id"] == "pwd-check"
    assert written["cases"][0]["outcome"] == "proposal"
    assert written["cases"][0]["raw_level"] == "safe"
    assert written["cases"][0]["cli_level"] == "safe"

    def fail_propose(prompt: str, ctx: Context, model: str) -> CommandSuggestion:
        raise LLMError("auth failed", kind="auth")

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
