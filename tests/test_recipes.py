"""Tests for local TOML recipe loading, validation, and safety preview."""

from __future__ import annotations

import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from shell_sensei.models import Context
from shell_sensei.recipes import (
    RecipeError,
    RecipePreview,
    RecipeSavePreview,
    RecipeSaveRefused,
    load_recipes,
    preview_recipe,
    preview_recipe_save,
    save_recipe,
)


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


def test_preview_recipe_save_returns_exact_values_without_writing(tmp_path: Path) -> None:
    target = tmp_path / "recipes.toml"

    preview = preview_recipe_save("status", "git status -s", target, _ctx())

    assert preview.name == "status"
    assert preview.command == "git status -s"
    assert preview.path == target
    assert preview.verdict.level == "safe"
    assert not target.exists()
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize(
    ("name", "command"),
    [
        ("", "ls"),
        (" status", "ls"),
        ("status ", "ls"),
        ("bad\nname", "ls"),
        ("bad\x00name", "ls"),
        ("status", ""),
        ("status", "   "),
        ("status", "ls\npwd"),
        ("status", "ls\rpwd"),
        ("status", "ls\x00pwd"),
    ],
)
def test_preview_recipe_save_rejects_invalid_literal_inputs_without_printing_values(
    tmp_path: Path, name: str, command: str
) -> None:
    target = tmp_path / "recipes.toml"

    with pytest.raises(RecipeError) as exc_info:
        preview_recipe_save(name, command, target, _ctx())

    msg = str(exc_info.value)
    if name:
        assert name not in msg
    if command:
        assert command not in msg
    assert not target.exists()


@pytest.mark.parametrize(
    ("name", "command"),
    [
        ("status", "echo OPENAI_API_KEY=sk-live-looking-secret-123"),
        ("sk-live-looking-secret-123", "git status -s"),
        ("password=hunter2hunter2", "ls"),
        ("leak", "ghp_" + "a" * 36),
        ("status", "tool --password SYNTHETIC_PASSWORD_VALUE_123"),
        ("status", "tool --api-key SYNTHETIC_API_KEY_VALUE_456"),
    ],
)
def test_preview_recipe_save_refuses_credentials_in_name_or_command(
    tmp_path: Path, name: str, command: str
) -> None:
    target = tmp_path / "recipes.toml"

    with pytest.raises(RecipeError, match="detectable credential") as exc_info:
        preview_recipe_save(name, command, target, _ctx())

    msg = str(exc_info.value)
    assert name not in msg
    assert command not in msg
    assert "SYNTHETIC" not in msg
    assert not target.exists()


def test_preview_recipe_save_refuses_known_secret_from_sensitive_env_var(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    secret = "plain-known-secret-928374"
    monkeypatch.setenv("SHELL_SENSEI_TEST_API_KEY", secret)
    target = tmp_path / "recipes.toml"

    with pytest.raises(RecipeError, match="detectable credential") as exc_info:
        preview_recipe_save("leak", f"echo {secret}", target, _ctx())

    assert secret not in str(exc_info.value)
    assert not target.exists()


def test_preview_recipe_save_classifies_with_detected_shell_and_refuses_safety_cases(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from shell_sensei import recipes as recipes_module
    from shell_sensei.safety import classify as real_classify

    seen_contexts: list[Context] = []

    def spy_classify(command: str, ctx: Context) -> object:
        seen_contexts.append(ctx)
        return real_classify(command, ctx)

    monkeypatch.setattr(recipes_module, "classify", spy_classify)
    ctx = _ctx(shell="zsh")
    target = tmp_path / "recipes.toml"

    with pytest.raises(RecipeSaveRefused) as blocked:
        preview_recipe_save("wipe", "rm -rf /", target, ctx)
    assert blocked.value.exit_code == 2
    assert seen_contexts[-1] == ctx
    assert "wipe" not in str(blocked.value)
    assert "rm -rf /" not in str(blocked.value)

    with pytest.raises(RecipeSaveRefused) as sensitive:
        preview_recipe_save("creds", "cat ~/.aws/credentials", target, ctx)
    assert sensitive.value.exit_code == 1
    assert seen_contexts[-1] == ctx
    assert "creds" not in str(sensitive.value)
    assert "credentials" not in str(sensitive.value)

    caution = preview_recipe_save("clean", "rm old.log", target, ctx)
    assert caution.verdict.level == "caution"
    assert not target.exists()


def test_preview_recipe_save_rejects_duplicate_name_without_changing_file(tmp_path: Path) -> None:
    target = tmp_path / "recipes.toml"
    original = "# keep this comment\n[recipes]\ntaken = 'ls'\n"
    target.write_text(original, encoding="utf-8")

    with pytest.raises(RecipeError, match="Duplicate recipe name") as exc_info:
        preview_recipe_save("taken", "git status -s", target, _ctx())

    assert "taken" not in str(exc_info.value)
    assert "git status -s" not in str(exc_info.value)
    assert target.read_text(encoding="utf-8") == original
    assert list(tmp_path.iterdir()) == [target]


def test_save_refuses_existing_and_dangling_symlink_targets(tmp_path: Path) -> None:
    referent = tmp_path / "real.toml"
    original = "# keep\n[recipes]\nold = 'ls'\n"
    referent.write_text(original, encoding="utf-8")
    link = tmp_path / "recipes.toml"
    link.symlink_to(referent)

    assert load_recipes(link) == {"old": "ls"}
    assert preview_recipe("old", link, _ctx()).command == "ls"

    with pytest.raises(RecipeError, match="symlink"):
        preview_recipe_save("new", "git status -s", link, _ctx())
    assert link.is_symlink()
    assert referent.read_text(encoding="utf-8") == original

    dangling = tmp_path / "dangling.toml"
    missing = tmp_path / "missing.toml"
    dangling.symlink_to(missing)
    with pytest.raises(RecipeError, match="symlink"):
        preview_recipe_save("new", "git status -s", dangling, _ctx())
    assert dangling.is_symlink()
    assert not missing.exists()


def test_save_locked_recheck_refuses_symlink_created_after_preview(tmp_path: Path) -> None:
    target = tmp_path / "recipes.toml"
    preview = preview_recipe_save("new", "git status -s", target, _ctx())
    referent = tmp_path / "real.toml"
    original = "# keep\n[recipes]\nold = 'ls'\n"
    referent.write_text(original, encoding="utf-8")
    target.symlink_to(referent)

    with pytest.raises(RecipeError, match="symlink"):
        save_recipe(preview)

    assert target.is_symlink()
    assert referent.read_text(encoding="utf-8") == original
    assert sorted(path.name for path in tmp_path.iterdir()) == ["real.toml", "recipes.toml"]


def test_save_recipe_new_file_round_trips_quotes_backslashes_and_unicode(tmp_path: Path) -> None:
    target = tmp_path / "nested" / "recipes.toml"
    name = 'café "quoted" \\ name'
    command = "printf '%s\\t%s' 'héllo \"quoted\" \\\\ ünïcode 🚀' '\u0080'"

    preview = preview_recipe_save(name, command, target, _ctx())
    saved = save_recipe(preview)

    assert saved == target
    assert load_recipes(target) == {name: command}
    assert target.read_text(encoding="utf-8").startswith("[recipes]\n")
    assert [path.name for path in target.parent.iterdir()] == ["recipes.toml"]


def test_save_recipe_round_trips_valid_controls_and_unicode(tmp_path: Path) -> None:
    target = tmp_path / "recipes.toml"
    name = "café-🚀"
    command = "echo '\t\x01\x08\x0e\x1f\x7f\u0080\u009f café 中文 🚀'"

    save_recipe(preview_recipe_save(name, command, target, _ctx()))

    raw = target.read_text(encoding="utf-8")
    assert "\\u007f" in raw.lower()
    assert "\x7f" not in raw
    assert "café" in raw
    assert "🚀" in raw
    assert load_recipes(target) == {name: command}


def test_save_recipe_preserves_existing_recipes_comments_and_crlf(tmp_path: Path) -> None:
    target = tmp_path / "recipes.toml"
    original = (
        "# top comment\r\n"
        "[recipes]\r\n"
        "# keep me\r\n"
        "old = 'echo $HOME' # inline\r\n"
        '"disk usage" = "du -sh ."\r\n'
        'triple = """printf \'ok\'"""\r\n'
    )
    target.write_bytes(original.encode("utf-8"))

    save_recipe(preview_recipe_save("new", "git status -s", target, _ctx()))

    raw = target.read_bytes().decode("utf-8")
    assert raw.startswith(original)
    assert raw.endswith('new = "git status -s"\r\n')
    assert load_recipes(target) == {
        "old": "echo $HOME",
        "disk usage": "du -sh .",
        "triple": "printf 'ok'",
        "new": "git status -s",
    }
    assert [path.name for path in tmp_path.iterdir()] == ["recipes.toml"]


@pytest.mark.parametrize(
    "content",
    [
        'recipes = { old = "ls" }\n',
        'recipes.old = "ls"\n',
    ],
)
def test_preview_recipe_save_refuses_other_accepted_schema_forms_preserving_file(
    tmp_path: Path, content: str
) -> None:
    target = tmp_path / "recipes.toml"
    target.write_text(content, encoding="utf-8")
    assert load_recipes(target) == {"old": "ls"}

    with pytest.raises(RecipeError, match=r"must use a \[recipes\] table"):
        preview_recipe_save("new", "git status -s", target, _ctx())

    assert target.read_text(encoding="utf-8") == content


def test_preview_recipe_save_refuses_malformed_existing_file_preserving_it(tmp_path: Path) -> None:
    target = tmp_path / "recipes.toml"
    original = "[recipes]\nold = 123\n"
    target.write_text(original, encoding="utf-8")

    with pytest.raises(RecipeError, match="must be a string"):
        preview_recipe_save("new", "git status -s", target, _ctx())

    assert target.read_text(encoding="utf-8") == original


def test_save_recipe_failure_leaves_original_and_no_temp_or_lock_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "recipes.toml"
    original = "# keep\n[recipes]\nold = 'ls'\n"
    target.write_text(original, encoding="utf-8")
    preview = preview_recipe_save("new", "git status -s", target, _ctx())
    real_replace = os.replace

    def failing_replace(src: str | os.PathLike[str], dst: str | os.PathLike[str]) -> None:
        if Path(dst) == target:
            raise OSError("simulated replace failure")
        real_replace(src, dst)

    monkeypatch.setattr("shell_sensei.recipes.os.replace", failing_replace)

    with pytest.raises(RecipeError, match="Could not write recipe file"):
        save_recipe(preview)

    assert target.read_text(encoding="utf-8") == original
    assert sorted(path.name for path in tmp_path.iterdir()) == ["recipes.toml"]


def test_save_recipe_new_file_failure_leaves_no_target_or_artifacts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "recipes.toml"
    preview = preview_recipe_save("new", "git status -s", target, _ctx())

    def failing_fsync(fd: int) -> None:
        raise OSError("simulated fsync failure")

    monkeypatch.setattr("shell_sensei.recipes.os.fsync", failing_fsync)

    with pytest.raises(RecipeError, match="Could not write recipe file"):
        save_recipe(preview)

    assert not target.exists()
    assert list(tmp_path.iterdir()) == []


def test_concurrent_saves_do_not_lose_updates(tmp_path: Path) -> None:
    target = tmp_path / "recipes.toml"
    target.write_text("# keep\n[recipes]\n", encoding="utf-8")
    names = ("alpha", "beta", "gamma")
    previews = [preview_recipe_save(name, "git status -s", target, _ctx()) for name in names]

    with ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(save_recipe, previews))

    assert load_recipes(target) == {name: "git status -s" for name in names}
    assert target.read_text(encoding="utf-8").startswith("# keep\n[recipes]\n")
    assert [path.name for path in tmp_path.iterdir()] == ["recipes.toml"]


def test_concurrent_same_name_saves_allow_only_one_entry(tmp_path: Path) -> None:
    target = tmp_path / "recipes.toml"
    first = preview_recipe_save("dup", "git status -s", target, _ctx())
    second = preview_recipe_save("dup", "git diff", target, _ctx())

    def attempt(preview: RecipeSavePreview) -> str:
        try:
            save_recipe(preview)
        except RecipeError:
            return "duplicate"
        return "saved"

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(attempt, [first, second]))

    assert sorted(results) == ["duplicate", "saved"]
    saved = load_recipes(target)
    assert list(saved) == ["dup"]
    assert saved["dup"] in ("git status -s", "git diff")
    assert [path.name for path in tmp_path.iterdir()] == ["recipes.toml"]
