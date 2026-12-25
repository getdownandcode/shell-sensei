"""Tests for local TOML recipe loading, validation, and safety preview."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

from shell_sensei.models import Context
from shell_sensei.recipes import RecipeError, RecipePreview, load_recipes, preview_recipe


def _ctx(shell: str = "zsh", os_name: str = "macOS") -> Context:
    return Context(os=os_name, shell=shell, cwd="/Users/dev/project", tools=["git", "ls"])


def test_load_recipes_parses_literal_single_line_commands(tmp_path: Path) -> None:
    recipe_file = tmp_path / "recipes.toml"
    content = (
        "[recipes]\n"
        'status = "git status -s"\n'
        "literal-env = 'echo $HOME ~/docs $(whoami)'\n"
        '"disk usage" = "du -sh ."\n'
        'markup = "echo [bold red]hi[/bold red]"\n'
    )
    recipe_file.write_text(content, encoding="utf-8")

    recipes = load_recipes(recipe_file)
    assert recipes == {
        "status": "git status -s",
        "literal-env": "echo $HOME ~/docs $(whoami)",
        "disk usage": "du -sh .",
        "markup": "echo [bold red]hi[/bold red]",
    }
    # Loading must not mutate the file or create sibling files.
    assert recipe_file.read_text(encoding="utf-8") == content
    assert list(tmp_path.iterdir()) == [recipe_file]


def test_load_recipes_accepts_empty_recipes_table(tmp_path: Path) -> None:
    recipe_file = tmp_path / "empty.toml"
    recipe_file.write_text("[recipes]\n", encoding="utf-8")
    assert load_recipes(recipe_file) == {}


def test_load_recipes_missing_and_directory_paths_raise_recipe_error(tmp_path: Path) -> None:
    missing = tmp_path / "missing.toml"
    with pytest.raises(RecipeError, match="not found"):
        load_recipes(missing)
    assert not missing.exists()

    directory = tmp_path / "dir.toml"
    directory.mkdir()
    with pytest.raises(RecipeError, match="not a file"):
        load_recipes(directory)


def test_load_recipes_malformed_toml_and_invalid_utf8_do_not_leak_contents(tmp_path: Path) -> None:
    secret = "sk-super-secret-value-98765"
    bad_toml = tmp_path / "bad.toml"
    bad_toml.write_text(f"[recipes]\nbroken = {secret} [\n", encoding="utf-8")

    with pytest.raises(RecipeError) as exc_info:
        load_recipes(bad_toml)
    msg = str(exc_info.value)
    assert str(bad_toml) in msg
    assert "Invalid TOML" in msg
    assert secret not in msg

    bad_utf8 = tmp_path / "bad_utf8.toml"
    bad_utf8.write_bytes(b"[recipes]\na = '\xff\xfe'\n")
    with pytest.raises(RecipeError, match="Invalid TOML"):
        load_recipes(bad_utf8)


@pytest.mark.parametrize(
    ("content", "expected_match"),
    [
        ("", r"\[recipes\]"),
        ('recipes = "ls"\n', "must be a table"),
        ('[recipe]\nstatus = "git status"\n', r"\[recipes\]"),
        ('imports = ["other.toml"]\n[recipes]\nstatus = "git status"\n', "unsupported top-level"),
        ('[recipes]\nstatus = "git status"\n\n[other]\na = "ls"\n', "unsupported top-level"),
        ('[recipes]\n"" = "ls"\n', "invalid recipe name"),
        ('[recipes]\n"   " = "ls"\n', "invalid recipe name"),
        ('[recipes]\n" status " = "ls"\n', "invalid recipe name"),
        ('[recipes]\n"bad\\nname" = "ls"\n', "invalid recipe name"),
        ('[recipes]\n"bad\\u0000name" = "ls"\n', "invalid recipe name"),
        ('[recipes]\n"bad\\u0085name" = "ls"\n', "invalid recipe name"),
        ('[recipes]\n"bad\\u2028name" = "ls"\n', "invalid recipe name"),
        ("[recipes]\ncount = 42\n", "must be a string"),
        ("[recipes]\nenabled = true\n", "must be a string"),
        ('[recipes]\nitems = ["ls"]\n', "must be a string"),
        ('[recipes.nested]\ncmd = "ls"\n', "must be a string"),
        ('[recipes]\nempty = ""\n', "must not be empty"),
        ('[recipes]\nblank = "   "\n', "must not be empty"),
        ('[recipes]\nmulti = "ls\\npwd"\n', "single line"),
        ('[recipes]\ncr = "ls\\rpwd"\n', "single line"),
        ('[recipes]\nnul = "ls\\u0000pwd"\n', "single line"),
        ('[recipes]\nvt = "ls\\u000bpwd"\n', "single line"),
        ('[recipes]\nff = "ls\\u000cpwd"\n', "single line"),
        ('[recipes]\nfs = "ls\\u001cpwd"\n', "single line"),
        ('[recipes]\ngs = "ls\\u001dpwd"\n', "single line"),
        ('[recipes]\nrs = "ls\\u001epwd"\n', "single line"),
        ('[recipes]\nnel = "ls\\u0085pwd"\n', "single line"),
        ('[recipes]\nls = "ls\\u2028pwd"\n', "single line"),
        ('[recipes]\nps = "ls\\u2029pwd"\n', "single line"),
    ],
)
def test_load_recipes_rejects_invalid_schema_and_entries(
    tmp_path: Path, content: str, expected_match: str
) -> None:
    recipe_file = tmp_path / "invalid.toml"
    recipe_file.write_text(content, encoding="utf-8")

    with pytest.raises(RecipeError, match=expected_match):
        load_recipes(recipe_file)


def test_preview_recipe_classifies_with_detected_shell_and_literal_command(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from shell_sensei import recipes as recipes_module
    from shell_sensei.safety import classify as real_classify

    recipe_file = tmp_path / "recipes.toml"
    recipe_file.write_text(
        "[recipes]\n"
        'status = "git status -s"\n'
        'show-env = "echo $HOME"\n'
        'delete-log = "rm old.log"\n'
        'wipe = "rm -rf /"\n',
        encoding="utf-8",
    )

    seen_contexts: list[Context] = []

    def spy_classify(command: str, ctx: Context) -> object:
        seen_contexts.append(ctx)
        return real_classify(command, ctx)

    monkeypatch.setattr(recipes_module, "classify", spy_classify)

    ps_ctx = _ctx(shell="powershell", os_name="Windows")
    ps_preview = preview_recipe("status", recipe_file, ps_ctx)
    assert isinstance(ps_preview, RecipePreview)
    assert ps_preview.name == "status"
    assert ps_preview.command == "git status -s"
    assert ps_preview.verdict.level == "safe"
    assert ps_preview.verdict.reasons
    assert seen_contexts[-1] == ps_ctx

    env_preview = preview_recipe("show-env", recipe_file, _ctx())
    assert env_preview.command == "echo $HOME"
    assert "$HOME" in env_preview.command

    caution_preview = preview_recipe("delete-log", recipe_file, _ctx())
    assert caution_preview.verdict.level == "caution"
    assert caution_preview.verdict.reasons

    blocked_preview = preview_recipe("wipe", recipe_file, _ctx())
    assert blocked_preview.verdict.level == "blocked"
    assert blocked_preview.verdict.reasons


def test_preview_recipe_requires_exact_literal_name(tmp_path: Path) -> None:
    recipe_file = tmp_path / "recipes.toml"
    recipe_file.write_text('[recipes]\n"Git-Status" = "git status -s"\n', encoding="utf-8")

    for missing_name in ("git-status", " Git-Status ", "missing"):
        with pytest.raises(RecipeError, match="not found"):
            preview_recipe(missing_name, recipe_file, _ctx())


def test_preview_recipe_never_imports_litellm_or_spawns_subprocess(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    recipe_file = tmp_path / "recipes.toml"
    recipe_file.write_text('[recipes]\nwipe = "rm -rf /"\n', encoding="utf-8")

    def fail_subprocess(*args: object, **kwargs: object) -> None:
        pytest.fail("recipes must never spawn subprocesses")

    monkeypatch.setattr(subprocess, "run", fail_subprocess)
    monkeypatch.setattr(subprocess, "Popen", fail_subprocess)
    result = preview_recipe("wipe", recipe_file, _ctx())
    assert result.verdict.level == "blocked"


def test_importing_recipes_does_not_import_litellm() -> None:
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys, shell_sensei.recipes; assert 'litellm' not in sys.modules",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
