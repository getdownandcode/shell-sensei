"""Read-only loading, validation, and safety preview for local TOML recipes."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from shell_sensei.config import TOMLDecodeFailure, read_toml_file
from shell_sensei.models import Context, Verdict
from shell_sensei.safety import classify


class RecipeError(ValueError):
    """Raised when a recipe file or recipe entry cannot be read or validated."""


@dataclass(frozen=True)
class RecipePreview:
    """Literal command and deterministic safety verdict for one named recipe."""

    name: str
    command: str
    verdict: Verdict


_LINE_BREAK_CHARS: frozenset[str] = frozenset(
    {"\n", "\r", "\x0b", "\x0c", "\x1c", "\x1d", "\x1e", "\x85", "\u2028", "\u2029"}
)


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
