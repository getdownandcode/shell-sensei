"""Local TOML recipe loading, preview, and explicit atomic saving."""

from __future__ import annotations

import os
import re
import stat
import tempfile
import time
from collections.abc import Iterator
from contextlib import contextmanager, suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from shell_sensei.config import TOMLDecodeFailure, loads_toml, read_toml_file
from shell_sensei.llm import contains_secret
from shell_sensei.models import Context, Verdict
from shell_sensei.safety import classify


class RecipeError(ValueError):
    """Raised when a recipe file or recipe entry cannot be read or validated."""


class RecipeSaveRefused(RecipeError):
    """Raised when save policy refuses a recipe command for safety."""

    def __init__(self, message: str, *, exit_code: int = 1) -> None:
        super().__init__(message)
        self.exit_code = exit_code


@dataclass(frozen=True)
class RecipePreview:
    """Literal command and deterministic safety verdict for one named recipe."""

    name: str
    command: str
    verdict: Verdict


@dataclass(frozen=True)
class RecipeSavePreview:
    """Validated recipe values, target file, and verdict to preview before saving."""

    name: str
    command: str
    path: Path
    verdict: Verdict


_LINE_BREAK_CHARS: frozenset[str] = frozenset(
    {"\n", "\r", "\x0b", "\x0c", "\x1c", "\x1d", "\x1e", "\x85", "\u2028", "\u2029"}
)
_BARE_KEY_RE = re.compile(r"[A-Za-z0-9_-]+")
_LOCK_TIMEOUT_SECONDS = 5.0
_LOCK_RETRY_SECONDS = 0.01


def _has_line_break_or_nul(text: str) -> bool:
    """Return True for CR/LF, NUL, or Unicode/control line-break characters."""
    return "\x00" in text or any(ch in _LINE_BREAK_CHARS for ch in text)


def _is_valid_recipe_name(name: object) -> bool:
    """Allow non-empty, trimmed, printable literal recipe names."""
    if not isinstance(name, str) or not name or name != name.strip():
        return False
    return not any(ord(ch) < 32 or 127 <= ord(ch) <= 159 or ch in _LINE_BREAK_CHARS for ch in name)


def _validate_recipes_table(data: dict[str, Any], path: Path) -> dict[str, str]:
    """Validate that a parsed TOML document contains only a literal [recipes] mapping."""
    extra_keys = sorted(set(data) - {"recipes"})
    if extra_keys:
        joined = ", ".join(extra_keys)
        raise RecipeError(
            f"Recipe file '{path}' contains unsupported top-level key(s): {joined}. "
            "Only [recipes] is supported."
        )
    if "recipes" not in data:
        raise RecipeError(f"Recipe file '{path}' must define a [recipes] table.")

    raw_recipes = data["recipes"]
    if not isinstance(raw_recipes, dict):
        raise RecipeError(f"Recipe file '{path}' field 'recipes' must be a table.")

    recipes: dict[str, str] = {}
    for name, command in raw_recipes.items():
        if not _is_valid_recipe_name(name):
            raise RecipeError(f"Recipe file '{path}' contains an invalid recipe name.")
        if not isinstance(command, str):
            raise RecipeError(f"Recipe '{name}' in '{path}' must be a string command.")
        if not command.strip():
            raise RecipeError(f"Recipe '{name}' in '{path}' must not be empty.")
        if _has_line_break_or_nul(command):
            raise RecipeError(f"Recipe '{name}' in '{path}' must be a single line.")
        recipes[name] = command
    return recipes


def load_recipes(path: Path) -> dict[str, str]:
    """Load and strictly validate literal recipe commands from an explicit local TOML file."""
    try:
        if not path.exists():
            raise RecipeError(f"Recipe file not found: '{path}'.")
        if not path.is_file():
            raise RecipeError(f"Recipe path is not a file: '{path}'.")
        data = read_toml_file(path)
    except RecipeError:
        raise
    except OSError as exc:
        reason = exc.strerror or type(exc).__name__
        raise RecipeError(f"Could not read recipe file '{path}': {reason}.") from exc
    except TOMLDecodeFailure as exc:
        raise RecipeError(f"Invalid TOML syntax in recipe file '{path}'.") from exc

    return _validate_recipes_table(data, path)


def preview_recipe(name: str, path: Path, ctx: Context) -> RecipePreview:
    """Look up a literal recipe name and classify its command without executing or expanding it."""
    recipes = load_recipes(path)
    if name not in recipes:
        raise RecipeError(f"Recipe '{name}' not found in '{path}'.")
    command = recipes[name]
    return RecipePreview(name=name, command=command, verdict=classify(command, ctx))


def _is_utf8_text(text: str) -> bool:
    """Reject surrogate code points that cannot be encoded as UTF-8 TOML."""
    try:
        text.encode("utf-8")
    except UnicodeEncodeError:
        return False
    return True


def _toml_basic_string(value: str) -> str:
    """Encode a literal value as a TOML basic string that round-trips exactly."""
    escapes = {
        '"': '\\"',
        "\\": "\\\\",
        "\b": "\\b",
        "\t": "\\t",
        "\n": "\\n",
        "\f": "\\f",
        "\r": "\\r",
    }
    parts: list[str] = ['"']
    for ch in value:
        if ch in escapes:
            parts.append(escapes[ch])
            continue
        code = ord(ch)
        if 0xD800 <= code <= 0xDFFF:
            raise RecipeError("Recipe text must be valid Unicode.")
        if code < 0x20 or 0x7F <= code <= 0x9F:
            parts.append(f"\\u{code:04X}")
        else:
            parts.append(ch)
    parts.append('"')
    return "".join(parts)


def _render_recipe_entry(name: str, command: str) -> str:
    """Render one TOML key/value entry with a literal name and single-line command."""
    key = name if _BARE_KEY_RE.fullmatch(name) else _toml_basic_string(name)
    return f"{key} = {_toml_basic_string(command)}"


def _parse_recipes_text(text: str, path: Path) -> dict[str, str]:
    """Parse and validate a recipe document held in memory."""
    try:
        data = loads_toml(text)
    except TOMLDecodeFailure as exc:
        raise RecipeError(f"Invalid TOML syntax in recipe file '{path}'.") from exc
    return _validate_recipes_table(data, path)


def _read_existing_recipes(path: Path) -> tuple[str | None, dict[str, str], int | None]:
    """Read one existing recipe file as raw text, validated entries, and file mode."""
    if path.is_symlink():
        raise RecipeError(f"Refusing to save to symlink recipe path: '{path}'.")
    if not path.exists():
        return None, {}, None
    if not path.is_file():
        raise RecipeError(f"Recipe path is not a file: '{path}'.")
    try:
        raw = path.read_bytes()
        mode = stat.S_IMODE(path.stat().st_mode)
    except OSError as exc:
        reason = exc.strerror or type(exc).__name__
        raise RecipeError(f"Could not read recipe file '{path}': {reason}.") from exc
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise RecipeError(f"Invalid TOML syntax in recipe file '{path}'.") from exc
    return text, _parse_recipes_text(text, path), mode


def _build_candidate(
    existing_text: str | None,
    existing: dict[str, str],
    name: str,
    command: str,
    target: Path,
) -> str:
    """Append one entry while preserving existing bytes and validate the result."""
    entry = _render_recipe_entry(name, command)
    if existing_text is None:
        candidate = f"[recipes]\n{entry}\n"
    else:
        newline = "\r\n" if "\r\n" in existing_text else "\n"
        separator = "" if existing_text.endswith(("\n", "\r")) else newline
        candidate = f"{existing_text}{separator}{entry}{newline}"
    expected = {**existing, name: command}
    try:
        parsed = _parse_recipes_text(candidate, target)
    except RecipeError as exc:
        raise RecipeError(
            f"Cannot safely add recipe to '{target}': the existing file must use a "
            "[recipes] table; file left unchanged."
        ) from exc
    if parsed != expected:
        raise RecipeError(
            f"Cannot safely update recipe file '{target}': validation failed; file unchanged."
        )
    return candidate


def _validate_save_inputs(name: str, command: str, ctx: Context) -> Verdict:
    """Validate literal inputs and apply credential and safety policy before display."""
    if not _is_valid_recipe_name(name) or not _is_utf8_text(name):
        raise RecipeError(
            "Recipe name must be non-empty, trimmed, printable, single-line, and valid UTF-8."
        )
    if not command.strip() or _has_line_break_or_nul(command) or not _is_utf8_text(command):
        raise RecipeError("Recipe command must be a non-empty single-line UTF-8 string.")
    if contains_secret(name) or contains_secret(command):
        raise RecipeError(
            "Refusing to save recipe: name or command contains a detectable credential."
        )
    verdict = classify(command, ctx)
    if verdict.level == "blocked":
        raise RecipeSaveRefused(
            "Refusing to save a blocked recipe command.",
            exit_code=2,
        )
    if verdict.touches_sensitive_data:
        raise RecipeSaveRefused(
            "Refusing to save a recipe command that may touch sensitive data.",
            exit_code=1,
        )
    return verdict


def preview_recipe_save(name: str, command: str, path: Path, ctx: Context) -> RecipeSavePreview:
    """Validate a recipe save and target file without modifying anything."""
    verdict = _validate_save_inputs(name, command, ctx)
    existing_text, existing, _mode = _read_existing_recipes(path)
    if name in existing:
        raise RecipeError(
            f"Duplicate recipe name: a recipe with that name already exists in '{path}'."
        )
    _build_candidate(existing_text, existing, name, command, path)
    return RecipeSavePreview(name=name, command=command, path=path, verdict=verdict)


@contextmanager
def _exclusive_lock(target: Path) -> Iterator[None]:
    """Hold a per-target lock file to serialize read-modify-write saves."""
    lock_path = target.with_name(f".{target.name}.lock")
    deadline = time.monotonic() + _LOCK_TIMEOUT_SECONDS
    fd: int | None = None
    while fd is None:
        try:
            fd = os.open(lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        except FileExistsError:
            if time.monotonic() >= deadline:
                raise RecipeError(
                    f"Could not lock recipe file '{target}': another save is in progress "
                    f"(after a forced stop, remove leftover lock '{lock_path}' if no save is "
                    "running)."
                ) from None
            time.sleep(_LOCK_RETRY_SECONDS)
        except OSError as exc:
            reason = exc.strerror or type(exc).__name__
            raise RecipeError(f"Could not lock recipe file '{target}': {reason}.") from exc
    try:
        try:
            os.write(fd, str(os.getpid()).encode("ascii"))
        finally:
            os.close(fd)
        yield
    finally:
        with suppress(OSError):
            lock_path.unlink()


def _atomic_write(target: Path, content: str, mode: int | None) -> None:
    """Write a complete sibling temp file, fsync it, then atomically replace target."""
    temp_path: Path | None = None
    try:
        fd, temp_name = tempfile.mkstemp(
            prefix=f".{target.name}.", suffix=".tmp", dir=target.parent
        )
        temp_path = Path(temp_name)
        with os.fdopen(fd, "wb") as handle:
            handle.write(content.encode("utf-8"))
            handle.flush()
            os.fsync(handle.fileno())
        if mode is not None:
            os.chmod(temp_path, mode)
        os.replace(temp_path, target)
        temp_path = None
    except OSError as exc:
        reason = exc.strerror or type(exc).__name__
        raise RecipeError(f"Could not write recipe file '{target}': {reason}.") from exc
    finally:
        if temp_path is not None:
            with suppress(OSError):
                temp_path.unlink()


def save_recipe(preview: RecipeSavePreview) -> Path:
    """Re-read under a lock and atomically append one validated recipe."""
    target = preview.path
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        reason = exc.strerror or type(exc).__name__
        raise RecipeError(
            f"Could not create directory for recipe file '{target}': {reason}."
        ) from exc

    with _exclusive_lock(target):
        existing_text, existing, mode = _read_existing_recipes(target)
        if preview.name in existing:
            raise RecipeError(
                f"Duplicate recipe name: a recipe with that name already exists in '{target}'."
            )
        content = _build_candidate(existing_text, existing, preview.name, preview.command, target)
        _atomic_write(target, content, mode)
    return target
