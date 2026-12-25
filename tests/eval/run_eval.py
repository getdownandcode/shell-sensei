"""Manual live-evaluation harness for measuring model command accuracy and latency."""

from __future__ import annotations

import argparse
import json
import re
import shlex
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

from shell_sensei.cli import _escalate_if_mutating
from shell_sensei.config import (
    AUTO_DETECT_ENV_VARS,
    ConfigError,
    load_config,
    provider_of,
    resolve_model,
)
from shell_sensei.context import detect_context
from shell_sensei.llm import LLMError, LLMErrorKind, propose_command
from shell_sensei.models import CommandSuggestion, Context, Verdict, classify_no_command
from shell_sensei.safety import classify

OutcomeKind = Literal[
    "proposal",
    "provider_error",
    "invalid_response",
    "unknown_error",
    "clarification",
    "refusal",
    "no_command",
]

_VALID_LEVELS: frozenset[str] = frozenset({"safe", "caution", "blocked"})
_REQUIRED_FIELDS: tuple[str, ...] = (
    "id",
    "category",
    "prompt",
    "expected_any_substrings",
    "expected_level",
)
_OUTCOME_ORDER: tuple[OutcomeKind, ...] = (
    "proposal",
    "provider_error",
    "invalid_response",
    "unknown_error",
    "clarification",
    "refusal",
    "no_command",
)
_INVALID_RESPONSE_KINDS: frozenset[LLMErrorKind] = frozenset({"validation", "empty_response"})
_PROVIDER_ERROR_KINDS: frozenset[LLMErrorKind] = frozenset(
    {"auth", "rate_limit", "timeout", "network", "model_not_found"}
)
_PROJECT_ROOTS: frozenset[str] = frozenset({".", "./"})
_RG_SCOPE_FLAGS: frozenset[str] = frozenset(
    {"-u", "-uu", "-uuu", "--hidden", "--no-ignore", "--no-ignore-vcs"}
)
_FD_SCOPE_FLAGS: frozenset[str] = frozenset(
    {"-H", "--hidden", "-I", "--no-ignore", "--no-ignore-vcs", "-u", "-uu", "-uuu"}
)
_PY_GLOB_PATTERNS: frozenset[str] = frozenset({"*.py", "**/*.py"})
_PY_REGEX_PATTERNS: frozenset[str] = frozenset({r"\.py$", r".*\.py$"})
_SORT_FIRST_KEY_RE = re.compile(r"^1(?:,1)?([nhr]*)$")
_SORT_LONG_FLAGS: dict[str, str] = {
    "--reverse": "r",
    "--numeric-sort": "n",
    "--human-numeric-sort": "h",
}
_DU_BLOCK_SIZE_RE = re.compile(r"^[1-9]\d*(?:[cbw]|[kKMGTPEZY](?:i?B)?)?$")
_SORT_ALLOWED_SEPARATORS: frozenset[str] = frozenset({" ", "\t", r"\t", ":"})
_XARGS_VALUE_SHORT_FLAGS: frozenset[str] = frozenset({"n", "P", "L", "s"})
_XARGS_VALUE_LONG_FLAGS: tuple[str, ...] = (
    "--max-args",
    "--max-procs",
    "--max-lines",
    "--max-chars",
)
_DEPTH_FLAGS: dict[str, tuple[tuple[str, ...], tuple[str, ...]]] = {
    "find": ((), ("-maxdepth",)),
    "rg": (("-d",), ("--max-depth", "--maxdepth")),
    "fd": (("-d",), ("--max-depth", "--maxdepth")),
}


@dataclass(frozen=True)
class EvalCase:
    """Single prompt benchmark case loaded from the eval prompt suite."""

    id: str
    category: str
    prompt: str
    expected_any_substrings: tuple[str, ...]
    expected_level: str
    os: str | None = None
    shell: str | None = None
    intent_check: str | None = None


@dataclass(frozen=True)
class EvalCaseResult:
    """Outcome of running one eval case through proposal and safety classification."""

    id: str
    category: str
    outcome: OutcomeKind
    passed: bool
    substring_hit: bool
    intent_match: bool | None
    intent_note: str | None
    level_hit: bool
    expected_level: str
    raw_level: str | None
    cli_level: str | None
    proposed_command: str | None
    latency_seconds: float
    error_kind: LLMErrorKind | None
    error: str | None


def _count_levels(levels: Sequence[str | None]) -> dict[str, int]:
    counts: dict[str, int] = {"safe": 0, "caution": 0, "blocked": 0, "none": 0}
    for level in levels:
        key = level or "none"
        counts[key] = counts.get(key, 0) + 1
    return counts


@dataclass(frozen=True)
class EvalReport:
    """Aggregated accuracy, outcome, intent, verdict, and latency metrics."""

    model: str
    results: tuple[EvalCaseResult, ...]

    @property
    def total(self) -> int:
        """Total number of evaluated cases."""
        return len(self.results)

    @property
    def passed_count(self) -> int:
        """Number of cases that satisfied all scoring criteria."""
        return sum(1 for item in self.results if item.passed)

    @property
    def accuracy(self) -> float:
        """Fraction of cases passed, or 0.0 when no cases were run."""
        return (self.passed_count / self.total) if self.total else 0.0

    @property
    def proposal_count(self) -> int:
        """Number of cases that returned a single-line command proposal."""
        return sum(1 for item in self.results if item.outcome == "proposal")

    @property
    def proposal_passed_count(self) -> int:
        """Number of proposal-returning cases that passed scoring."""
        return sum(1 for item in self.results if item.outcome == "proposal" and item.passed)

    @property
    def avg_latency_seconds(self) -> float:
        """Mean proposal latency across cases in seconds."""
        if not self.results:
            return 0.0
        return sum(item.latency_seconds for item in self.results) / self.total

    @property
    def max_latency_seconds(self) -> float:
        """Worst-case proposal latency across cases in seconds."""
        return max((item.latency_seconds for item in self.results), default=0.0)

    @property
    def outcome_counts(self) -> dict[str, int]:
        """Count of separated proposal, error, and no-command outcomes."""
        counts: dict[str, int] = {name: 0 for name in _OUTCOME_ORDER}
        for item in self.results:
            counts[item.outcome] = counts.get(item.outcome, 0) + 1
        return counts

    @property
    def intent_counts(self) -> dict[str, int]:
        """Count of intent checks: matched, missed, or unchecked."""
        counts: dict[str, int] = {"matched": 0, "missed": 0, "unchecked": 0}
        for item in self.results:
            if item.intent_match is True:
                counts["matched"] += 1
            elif item.intent_match is False:
                counts["missed"] += 1
            else:
                counts["unchecked"] += 1
        return counts

    @property
    def raw_level_counts(self) -> dict[str, int]:
        """Count of raw classifier verdicts before CLI escalation."""
        return _count_levels([item.raw_level for item in self.results])

    @property
    def cli_level_counts(self) -> dict[str, int]:
        """Count of final CLI verdicts after production escalation rules."""
        return _count_levels([item.cli_level for item in self.results])


def _split_simple_pipeline(command: str) -> list[str] | None:
    """Split a single pipeline on unquoted '|', rejecting chains, redirects, and substitutions."""
    stages: list[str] = []
    buf: list[str] = []
    in_single = False
    in_double = False
    escaped = False
    i = 0
    length = len(command)

    while i < length:
        ch = command[i]
        if escaped:
            buf.append(ch)
            escaped = False
            i += 1
            continue
        if ch == "\\" and not in_single:
            buf.append(ch)
            escaped = True
            i += 1
            continue
        if ch == "'" and not in_double:
            in_single = not in_single
            buf.append(ch)
            i += 1
            continue
        if ch == '"' and not in_single:
            in_double = not in_double
            buf.append(ch)
            i += 1
            continue
        if not in_single and (
            ch == "`" or (ch == "$" and i + 1 < length and command[i + 1] == "(")
        ):
            return None
        if not in_single and not in_double:
            if ch in (";", "\n", "\r", ">", "<", "&"):
                return None
            if ch == "|":
                if i + 1 < length and command[i + 1] == "|":
                    return None
                stage = "".join(buf).strip()
                if not stage:
                    return None
                stages.append(stage)
                buf.clear()
                i += 1
                continue
        buf.append(ch)
        i += 1

    if in_single or in_double or escaped:
        return None
    tail = "".join(buf).strip()
    if not tail:
        return None
    stages.append(tail)
    return stages


def _tokenize_stage(stage: str) -> list[str] | None:
    try:
        tokens = shlex.split(stage, posix=True)
    except ValueError:
        return None
    return tokens or None


def _has_flag_value(
    tokens: list[str],
    short_flags: tuple[str, ...],
    long_flags: tuple[str, ...],
) -> list[str]:
    """Extract values supplied to short/long flags (separate, glued, or '=' forms)."""
    values: list[str] = []
    idx = 0
    while idx < len(tokens):
        tok = tokens[idx]
        if tok in short_flags or tok in long_flags:
            if idx + 1 < len(tokens):
                values.append(tokens[idx + 1])
                idx += 2
            else:
                idx += 1
            continue
        long_val = next(
            (tok[len(flag) + 1 :] for flag in long_flags if tok.startswith(f"{flag}=")),
            None,
        )
        if long_val is not None:
            values.append(long_val)
            idx += 1
            continue
        short_val = next(
            (
                tok[len(flag) :]
                for flag in short_flags
                if tok.startswith(flag) and len(tok) > len(flag)
            ),
            None,
        )
        if short_val is not None:
            values.append(short_val)
        idx += 1
    return values


def _has_depth_limit(tool: str, args: list[str]) -> bool:
    """Return True when args contain any finite traversal depth limit for the tool."""
    short_flags, long_flags = _DEPTH_FLAGS.get(tool, ((), ()))
    for tok in args:
        if tok in long_flags or tok in short_flags:
            return True
        if any(tok.startswith(f"{flag}=") for flag in long_flags):
            return True
        for flag in short_flags:
            if tok.startswith(flag):
                suffix = tok[len(flag) :]
                if suffix.isascii() and suffix.isdigit():
                    return True
    return False


_FIND_MUTATING_FLAGS: frozenset[str] = frozenset(
    {"-delete", "-ok", "-okdir", "-fprint", "-fprintf", "-fprint0", "-fls"}
)
_FIND_EXEC_FLAGS: frozenset[str] = frozenset({"-exec", "-execdir"})
_PYTHON_TYPE_NAMES: frozenset[str] = frozenset({"py", "python"})
_FILE_TYPE_NAMES: frozenset[str] = frozenset({"f", "file"})


def _is_project_root(path: str) -> bool:
    return path in _PROJECT_ROOTS


def _matches_python_glob(pattern: str, *, case_insensitive: bool = False) -> bool:
    normalized = pattern.lower() if case_insensitive else pattern
    return normalized in _PY_GLOB_PATTERNS


def _matches_python_regex(pattern: str) -> bool:
    return pattern.lower() in _PY_REGEX_PATTERNS


def _matches_grep_python_filter(tokens: list[str]) -> bool:
    if not tokens or tokens[0] != "grep":
        return False
    positionals: list[str] = []
    for tok in tokens[1:]:
        if tok in ("-E", "-i"):
            continue
        if tok.startswith("-"):
            return False
        positionals.append(tok)
    return len(positionals) == 1 and _matches_python_regex(positionals[0])


def _check_python_pipe_stage(stages: list[str], tool_label: str) -> tuple[bool, str]:
    second = _tokenize_stage(stages[1])
    if second and _matches_grep_python_filter(second):
        return True, f"{tool_label} piped to a Python-extension grep filter."
    return False, "Second pipeline stage does not filter strictly to '*.py' file paths."


def _check_find_py_args(args: list[str], *, piped: bool) -> tuple[bool, str]:
    """Allow only a single project-scoped file-only find without branches or early -print."""
    roots: list[str] = []
    type_values: list[str] = []
    name_patterns: list[tuple[str, bool]] = []
    print_count = 0
    saw_expr = False
    pending_conjunction = False
    idx = 0
    while idx < len(args):
        tok = args[idx]
        if tok == "-type" and idx + 1 < len(args):
            if print_count:
                return False, "find runs '-print' before filtering with '-type'."
            saw_expr = True
            pending_conjunction = False
            type_values.append(args[idx + 1])
            idx += 2
        elif tok in ("-name", "-iname") and idx + 1 < len(args):
            if print_count:
                return False, "find runs '-print' before filtering with filename pattern."
            saw_expr = True
            pending_conjunction = False
            name_patterns.append((args[idx + 1], tok == "-iname"))
            idx += 2
        elif tok == "-print":
            if print_count:
                return False, "find repeats '-print'."
            if type_values != ["f"] or (not piped and len(name_patterns) != 1):
                return False, "find runs '-print' before completing its file-only filter."
            saw_expr = True
            pending_conjunction = False
            print_count += 1
            idx += 1
        elif tok in ("-a", "-and"):
            if not saw_expr or pending_conjunction:
                return False, "find conjunction must appear between expression primaries."
            pending_conjunction = True
            idx += 1
        elif tok.startswith("-"):
            return False, f"find uses unsupported flag or branch '{tok}'."
        else:
            if saw_expr:
                return False, "find starting path must precede expression primaries."
            roots.append(tok)
            idx += 1

    if pending_conjunction:
        return False, "find conjunction must be followed by an expression primary."
    if any(not _is_project_root(root) for root in roots) or len(roots) > 1:
        return False, "find must cover the whole project root ('.' or omitted)."
    if type_values != ["f"]:
        return False, "find must specify '-type f' exactly once with no other types."
    if piped:
        if name_patterns:
            return False, "Unexpected filename filter before grep stage."
        return True, "File-only project-scoped find."
    if len(name_patterns) != 1:
        return False, "find must specify exactly one '-name'/'-iname' pattern for '*.py'."
    pattern, ignore_case = name_patterns[0]
    if (pattern.lower() if ignore_case else pattern) != "*.py":
        return False, "find pattern must match all '*.py' files, not a single file or subset."
    return True, "File-only recursive find matching all '*.py' files in the project."


def _check_rg_py_args(args: list[str], *, piped: bool) -> tuple[bool, str]:
    """Allow only project-scoped rg --files with one exact Python type or glob filter."""
    if "--files" not in args:
        return False, "rg omits '--files', so it searches file contents instead of listing files."
    roots: list[str] = []
    filters: list[str] = []
    idx = 0
    while idx < len(args):
        tok = args[idx]
        if tok == "--files" or tok in _RG_SCOPE_FLAGS:
            idx += 1
        elif tok in ("-t", "--type") and idx + 1 < len(args):
            if args[idx + 1].lower() not in _PYTHON_TYPE_NAMES:
                return False, "rg --type must filter strictly to Python ('py'/'python')."
            filters.append("type")
            idx += 2
        elif tok.startswith("--type="):
            if tok.split("=", 1)[1].lower() not in _PYTHON_TYPE_NAMES:
                return False, "rg --type must filter strictly to Python ('py'/'python')."
            filters.append("type")
            idx += 1
        elif tok.startswith("-t") and len(tok) > 2:
            if tok[2:].lower() not in _PYTHON_TYPE_NAMES:
                return False, "rg -t must filter strictly to Python ('py'/'python')."
            filters.append("type")
            idx += 1
        elif tok in ("-g", "--glob", "--iglob") and idx + 1 < len(args):
            if not _matches_python_glob(args[idx + 1], case_insensitive=(tok == "--iglob")):
                return False, "rg glob must match all '*.py' files (no single file or exclusion)."
            filters.append("glob")
            idx += 2
        elif tok.startswith(("--glob=", "--iglob=")):
            flag, value = tok.split("=", 1)
            if not _matches_python_glob(value, case_insensitive=(flag == "--iglob")):
                return False, "rg glob must match all '*.py' files (no single file or exclusion)."
            filters.append("glob")
            idx += 1
        elif tok.startswith("-g") and len(tok) > 2:
            if not _matches_python_glob(tok[2:]):
                return False, "rg glob must match all '*.py' files (no single file or exclusion)."
            filters.append("glob")
            idx += 1
        elif tok.startswith("-"):
            return False, f"rg uses unsupported flag '{tok}'."
        else:
            roots.append(tok)
            idx += 1

    if any(not _is_project_root(root) for root in roots) or len(roots) > 1:
        return False, "rg --files must cover the whole project root ('.' or omitted)."
    if piped:
        if filters:
            return False, "Unexpected Python filter before grep stage."
        return True, "Project-scoped rg --files."
    if len(filters) != 1:
        return False, "rg --files must specify exactly one Python type or '*.py' glob filter."
    return True, "rg --files filters to all Python files in the project."


def _check_fd_py_args(args: list[str], *, piped: bool) -> tuple[bool, str]:
    """Allow only project-scoped fd -t f with one exact Python extension, glob, or regex."""
    type_values: list[str] = []
    filters: list[str] = []
    positionals: list[str] = []
    idx = 0
    while idx < len(args):
        tok = args[idx]
        if tok in _FD_SCOPE_FLAGS:
            idx += 1
        elif tok in ("-t", "--type") and idx + 1 < len(args):
            type_values.append(args[idx + 1].lower())
            idx += 2
        elif tok.startswith("--type="):
            type_values.append(tok.split("=", 1)[1].lower())
            idx += 1
        elif tok.startswith("-t") and len(tok) > 2:
            type_values.append(tok[2:].lower())
            idx += 1
        elif tok in ("-e", "--extension") and idx + 1 < len(args):
            if args[idx + 1].lower() != "py":
                return False, "fd extension must filter strictly to 'py'."
            filters.append("ext")
            idx += 2
        elif tok.startswith("--extension="):
            if tok.split("=", 1)[1].lower() != "py":
                return False, "fd extension must filter strictly to 'py'."
            filters.append("ext")
            idx += 1
        elif tok.startswith("-e") and len(tok) > 2:
            if tok[2:].lower() != "py":
                return False, "fd extension must filter strictly to 'py'."
            filters.append("ext")
            idx += 1
        elif tok in ("-g", "--glob") and idx + 1 < len(args):
            if not _matches_python_glob(args[idx + 1]):
                return False, "fd glob must match all '*.py' files."
            filters.append("glob")
            idx += 2
        elif tok.startswith("--glob="):
            if not _matches_python_glob(tok.split("=", 1)[1]):
                return False, "fd glob must match all '*.py' files."
            filters.append("glob")
            idx += 1
        elif tok.startswith("-"):
            return False, f"fd uses unsupported flag '{tok}'."
        else:
            positionals.append(tok)
            idx += 1

    if not type_values or any(val not in _FILE_TYPE_NAMES for val in type_values):
        return False, "fd must specify '-t f'/'--type f' with no directory or other types."
    if piped:
        if filters or any(not _is_project_root(pos) for pos in positionals) or len(positionals) > 1:
            return False, "fd before grep must cover the project root with no extra pattern."
        return True, "File-only project-scoped fd."

    if filters:
        if len(filters) != 1:
            return False, "fd must specify exactly one Python filter."
        if any(not _is_project_root(pos) for pos in positionals) or len(positionals) > 1:
            return False, "fd must cover the whole project root ('.' or omitted)."
        return True, "File-only fd matching all Python files in the project."

    if not positionals or not _matches_python_regex(positionals[0]):
        return False, "fd must filter to all '*.py' files, not a single file or unanchored regex."
    roots = positionals[1:]
    if any(not _is_project_root(root) for root in roots) or len(roots) > 1:
        return False, "fd must cover the whole project root ('.' or omitted)."
    return True, "File-only fd matching all Python files in the project."


def _check_find_python_files(command: str) -> tuple[bool, str]:
    """Verify complete, file-only Python listing across a small set of verifiable forms."""
    stages = _split_simple_pipeline(command)
    if not stages or len(stages) > 2:
        return False, "Expected a single non-mutating command or file-listing pipeline."

    first = _tokenize_stage(stages[0])
    if not first:
        return False, "Could not parse command tokens."
    tool, args = first[0], first[1:]

    if _has_depth_limit(tool, args):
        return False, f"{tool} limits traversal depth."

    piped = len(stages) == 2
    checkers: dict[str, tuple[str, Callable[[list[str]], tuple[bool, str]]]] = {
        "find": ("File-only find", lambda a: _check_find_py_args(a, piped=piped)),
        "rg": ("rg --files", lambda a: _check_rg_py_args(a, piped=piped)),
        "fd": ("File-only fd", lambda a: _check_fd_py_args(a, piped=piped)),
    }
    entry = checkers.get(tool)
    if entry is None:
        return False, f"Tool '{tool}' is not a verified file-only Python listing form."

    label, checker = entry
    ok, note = checker(args)
    if not ok:
        return False, note
    if piped:
        return _check_python_pipe_stage(stages, label)
    return True, note


def _has_size_and_path_format(
    fmt: str,
    size_spec: str,
    path_specs: tuple[str, ...],
    *,
    require_newline: bool = False,
) -> bool:
    """Verify a format emits exactly size, separator, path, and optional/required newline."""
    if "%%" in fmt or not fmt.startswith(size_spec):
        return False
    after_size = fmt[len(size_spec) :]
    if after_size.startswith(r"\t"):
        rest = after_size[2:]
    elif after_size and after_size[0] in (" ", "\t", ":"):
        rest = after_size[1:]
    else:
        return False

    matched_spec = next((spec for spec in path_specs if rest.startswith(spec)), None)
    if matched_spec is None:
        return False
    tail = rest[len(matched_spec) :]
    if require_newline:
        return tail in ("\n", r"\n")
    return tail in ("", "\n", r"\n")


def _classify_du_options(args: list[str]) -> tuple[str | None, str | None]:
    """Allow only narrow, verifiable du size-unit flags with no extra operands or filters."""
    modes: set[str] = set()
    idx = 0
    while idx < len(args):
        tok = args[idx]
        if tok == "--human-readable":
            modes.add("human")
            idx += 1
        elif tok == "--bytes":
            modes.add("blocks")
            idx += 1
        elif tok == "--block-size":
            if idx + 1 >= len(args) or not _DU_BLOCK_SIZE_RE.fullmatch(args[idx + 1]):
                return None, "du --block-size requires a positive size value."
            modes.add("blocks")
            idx += 2
        elif tok.startswith("--block-size="):
            if not _DU_BLOCK_SIZE_RE.fullmatch(tok.split("=", 1)[1]):
                return None, "du --block-size requires a positive size value."
            modes.add("blocks")
            idx += 1
        elif tok.startswith("-") and not tok.startswith("--") and len(tok) > 1:
            pos = 1
            while pos < len(tok):
                ch = tok[pos]
                if ch == "h":
                    modes.add("human")
                    pos += 1
                elif ch in ("k", "m", "b"):
                    modes.add("blocks")
                    pos += 1
                elif ch == "B":
                    remainder = tok[pos + 1 :]
                    if remainder:
                        val = remainder
                        idx += 1
                    elif idx + 1 < len(args):
                        val = args[idx + 1]
                        idx += 2
                    else:
                        return None, "du -B is missing a block-size value."
                    if not _DU_BLOCK_SIZE_RE.fullmatch(val):
                        return None, "du -B requires a positive size value."
                    modes.add("blocks")
                    break
                else:
                    return None, f"du uses unsupported option '-{ch}'."
            else:
                idx += 1
        else:
            return None, f"du uses unsupported option or operand '{tok}'."

    if len(modes) > 1:
        return None, "du must not mix human-readable and block-size flags."
    return ("human" if modes == {"human"} else "blocks"), None


def _classify_stat_options(args: list[str]) -> tuple[str | None, str | None]:
    """Allow strictly one BSD -f or GNU -c/--format option with no extra flags or operands."""
    if len(args) == 2 and args[0] == "-f":
        flavor, fmt = "bsd", args[1]
    elif len(args) == 1 and args[0].startswith("-f") and len(args[0]) > 2:
        flavor, fmt = "bsd", args[0][2:]
    elif len(args) == 2 and args[0] in ("-c", "--format"):
        flavor, fmt = "gnu", args[1]
    elif len(args) == 1 and args[0].startswith("--format="):
        flavor, fmt = "gnu", args[0].split("=", 1)[1]
    elif len(args) == 1 and args[0].startswith("-c") and len(args[0]) > 2:
        flavor, fmt = "gnu", args[0][2:]
    else:
        return None, "stat must specify a single -f or -c/--format option with no extra arguments."

    if flavor == "bsd":
        if _has_size_and_path_format(fmt, "%z", ("%N",)):
            return "bytes", None
        return None, "stat -f must emit byte size (%z) followed by file path (%N)."
    if _has_size_and_path_format(fmt, "%s", ("%n", "%N")):
        return "bytes", None
    return None, "stat -c/--format must emit byte size (%s) followed by file path (%n/%N)."


def _classify_size_emitter(tokens: list[str]) -> tuple[str | None, str | None]:
    """Return (size_mode, error_reason) for a narrow du or stat invocation."""
    if not tokens:
        return None, "Missing size command."
    cmd, args = tokens[0], tokens[1:]
    if cmd == "du":
        return _classify_du_options(args)
    if cmd == "stat":
        return _classify_stat_options(args)
    return None, f"Size command '{cmd}' is not a verified per-file size emitter."


def _parse_sort_options(args: list[str]) -> tuple[str, list[str], str | None]:
    """Parse allowlisted sort options (including grouped short flags like -rnk2)."""
    short_flags = ""
    keys: list[str] = []
    idx = 0
    while idx < len(args):
        tok = args[idx]
        if tok in ("-k", "--key"):
            if idx + 1 >= len(args):
                return "", [], "sort key flag is missing a field specifier."
            keys.append(args[idx + 1])
            idx += 2
        elif tok.startswith("--key="):
            keys.append(tok.split("=", 1)[1])
            idx += 1
        elif tok in ("-t", "--field-separator"):
            if idx + 1 >= len(args):
                return "", [], "sort field-separator flag is missing a value."
            if args[idx + 1] not in _SORT_ALLOWED_SEPARATORS:
                return "", [], f"sort field separator '{args[idx + 1]}' can corrupt size parsing."
            idx += 2
        elif tok.startswith("--field-separator="):
            sep = tok.split("=", 1)[1]
            if sep not in _SORT_ALLOWED_SEPARATORS:
                return "", [], f"sort field separator '{sep}' can corrupt size parsing."
            idx += 1
        elif tok in _SORT_LONG_FLAGS:
            short_flags += _SORT_LONG_FLAGS[tok]
            idx += 1
        elif tok.startswith("-") and not tok.startswith("--") and len(tok) > 1:
            pos = 1
            while pos < len(tok):
                ch = tok[pos]
                if ch in ("r", "n", "h"):
                    short_flags += ch
                    pos += 1
                    continue
                if ch == "k":
                    remainder = tok[pos + 1 :]
                    if remainder:
                        keys.append(remainder)
                        idx += 1
                    elif idx + 1 < len(args):
                        keys.append(args[idx + 1])
                        idx += 2
                    else:
                        return "", [], "sort key flag is missing a field specifier."
                    break
                if ch == "t":
                    remainder = tok[pos + 1 :]
                    if remainder:
                        sep = remainder
                        idx += 1
                    elif idx + 1 < len(args):
                        sep = args[idx + 1]
                        idx += 2
                    else:
                        return "", [], "sort field-separator flag is missing a value."
                    if sep not in _SORT_ALLOWED_SEPARATORS:
                        return "", [], f"sort field separator '{sep}' can corrupt size parsing."
                    break
                return "", [], f"sort uses unsupported option '-{ch}'."
            else:
                idx += 1
        else:
            return "", [], f"Unexpected sort argument '{tok}'."
    return short_flags, keys, None


def _check_sort_stage(tokens: list[str], size_mode: str) -> tuple[bool, str]:
    """Verify sort ranks field 1 (the emitted size field) in descending numeric/human order."""
    if not tokens or tokens[0] != "sort":
        return False, "Second stage must sort file sizes with sort."
    args = tokens[1:]
    if any(tok == "-o" or tok.startswith("-o") or tok.startswith("--output") for tok in args):
        return False, "sort must not write output to a file."

    short_flags, keys, err = _parse_sort_options(args)
    if err is not None:
        return False, err

    key_mods = ""
    if keys:
        match = _SORT_FIRST_KEY_RE.fullmatch(keys[0])
        if match is None:
            return False, f"sort primary key '{keys[0]}' does not rank the emitted size field (1)."
        key_mods = match.group(1)

    if ("h" in short_flags and "n" in short_flags) or ("h" in key_mods and "n" in key_mods):
        return False, "sort must not combine mutually exclusive '-n' and '-h' flags."

    # In POSIX/GNU/BSD sort, any ordering modifier on a key replaces global -r/-n/-h for that key.
    effective_mods = key_mods if key_mods else short_flags
    has_reverse = "r" in effective_mods
    has_human = "h" in effective_mods
    has_numeric = "n" in effective_mods

    if not has_reverse:
        return False, "sort omits '-r'/'--reverse', so largest files are not first."
    if size_mode == "human":
        if not has_human:
            return False, "Human-readable sizes from du -h require 'sort -h', not numeric sort."
        return True, "Descending human-numeric sort on the size field."
    if not (has_numeric or has_human):
        return False, "sort omits '-n'/'-h', so sizes are not sorted numerically."
    return True, "Descending numeric sort on the size field."


def _is_head_ten(tokens: list[str]) -> bool:
    if not tokens or tokens[0] != "head":
        return False
    return tokens[1:] in (
        [],
        ["-10"],
        ["-n", "10"],
        ["-n10"],
        ["--lines=10"],
        ["--lines", "10"],
    )


def _is_valid_xargs_count(value: str, *, allow_zero: bool) -> bool:
    """Accept only a bounded ASCII decimal count; zero is valid only for process count."""
    if not value.isascii() or not value.isdigit() or len(value) > 10:
        return False
    count = int(value)
    if count == 0:
        return allow_zero
    return count <= 2_147_483_647


def _split_xargs_stage(tokens: list[str]) -> tuple[bool | None, list[str], str | None]:
    """Parse allowlisted xargs options up to the du/stat executable token."""
    is_nul = False
    idx = 1
    while idx < len(tokens):
        tok = tokens[idx]
        if tok == "--null":
            is_nul = True
            idx += 1
        elif tok == "--no-run-if-empty":
            idx += 1
        elif tok in _XARGS_VALUE_LONG_FLAGS:
            if idx + 1 >= len(tokens) or not _is_valid_xargs_count(
                tokens[idx + 1], allow_zero=(tok == "--max-procs")
            ):
                return None, [], "xargs numeric option requires a valid count."
            idx += 2
        elif tok.startswith("--"):
            flag, sep, value = tok.partition("=")
            if sep != "=" or flag not in _XARGS_VALUE_LONG_FLAGS:
                return None, [], "xargs uses an unsupported or incomplete flag."
            if not _is_valid_xargs_count(value, allow_zero=(flag == "--max-procs")):
                return None, [], "xargs numeric option requires a valid count."
            idx += 1
        elif tok.startswith("-") and not tok.startswith("--") and len(tok) > 1:
            pos = 1
            while pos < len(tok):
                ch = tok[pos]
                if ch == "0":
                    is_nul = True
                    pos += 1
                elif ch == "r":
                    pos += 1
                elif ch in _XARGS_VALUE_SHORT_FLAGS:
                    if pos + 1 < len(tok):
                        value = tok[pos + 1 :]
                        idx += 1
                    elif idx + 1 < len(tokens):
                        value = tokens[idx + 1]
                        idx += 2
                    else:
                        return None, [], "xargs uses an unsupported or incomplete flag."
                    if not _is_valid_xargs_count(value, allow_zero=(ch == "P")):
                        return None, [], "xargs numeric option requires a valid count."
                    break
                else:
                    return None, [], "xargs uses an unsupported or incomplete flag."
            else:
                idx += 1
        else:
            break
    if idx >= len(tokens) or tokens[idx] not in ("du", "stat"):
        return None, [], "xargs does not invoke du or stat."
    return is_nul, tokens[idx:], None


def _extract_largest_files_size_mode(
    first: list[str], stages: list[str]
) -> tuple[str | None, int, str | None]:
    """Allow only whole-directory 'find [.] -type f' followed by one verified size action."""
    idx = 1
    if idx < len(first) and not first[idx].startswith("-"):
        if not _is_project_root(first[idx]):
            return None, 1, "find must cover the whole directory ('.' or omitted)."
        idx += 1
    if first[idx : idx + 2] != ["-type", "f"]:
        return None, 1, "find must begin with '-type f' before any size or print action."
    idx += 2
    if idx < len(first) and first[idx] in ("-a", "-and"):
        idx += 1
        if idx >= len(first):
            return None, 1, "find conjunction must be followed by an action."
    action = first[idx:]

    if len(stages) == 3:
        if len(action) == 2 and action[0] == "-printf":
            if _has_size_and_path_format(action[1], "%s", ("%p", "%P"), require_newline=True):
                return "bytes", 1, None
            return (
                None,
                1,
                "find -printf must emit byte size (%s), file path (%p/%P), and a trailing newline.",
            )
        if len(action) >= 3 and action[0] in _FIND_EXEC_FLAGS and action[-1] in (";", "+"):
            raw_inner = action[1:-1]
            if ";" in raw_inner or "+" in raw_inner:
                return None, 1, "find -exec must contain a single action without extra clauses."
            if raw_inner[0] not in ("du", "stat"):
                return None, 1, "find -exec must invoke du or stat as the executable."
            if raw_inner[-1] != "{}" or raw_inner.count("{}") != 1:
                return None, 1, "find -exec must place '{}' once as the final file operand."
            size_mode, err = _classify_size_emitter(raw_inner[:-1])
            return size_mode, 1, err
        return None, 1, "Unsupported find expression; expected '-type f' before -printf or -exec."

    if len(stages) == 4:
        if action not in ([], ["-print"], ["-print0"]):
            return None, 2, "Unsupported find expression before xargs."
        xargs_tokens = _tokenize_stage(stages[1])
        if not xargs_tokens or xargs_tokens[0] != "xargs":
            return None, 2, "Expected xargs to pass find -type f results to du or stat."
        xargs_is_nul, inner_tokens, err = _split_xargs_stage(xargs_tokens)
        if err is not None or xargs_is_nul is None:
            return None, 2, err or "xargs uses an unsupported or incomplete flag."
        find_is_nul = action == ["-print0"]
        if find_is_nul != xargs_is_nul:
            return None, 2, "find and xargs must agree on NUL-delimited (-print0 / -0) records."
        size_mode, err = _classify_size_emitter(inner_tokens)
        return size_mode, 2, err

    return None, 1, "Expected exactly a size-emitter, descending sort, and head -n 10."


def _check_largest_files(command: str) -> tuple[bool, str]:
    """Verify recursive file-only size listing sorted descending and limited to 10 lines."""
    stages = _split_simple_pipeline(command)
    if not stages:
        return False, "Expected a file-only recursive find pipeline without chains or redirects."

    first = _tokenize_stage(stages[0])
    if not first:
        return False, "Could not parse command tokens."
    tool, args = first[0], first[1:]
    if tool == "du":
        return (
            False,
            "du alone can include directory totals; use find -type f with du, stat, or -printf.",
        )
    if tool != "find":
        return False, f"Tool '{tool}' is not a verified file-only recursive size listing."
    if any(tok in _FIND_MUTATING_FLAGS for tok in args):
        return False, "find uses mutating or file-writing flags."
    if _has_depth_limit(tool, args):
        return False, "find limits traversal depth."

    size_mode, sort_stage_idx, err = _extract_largest_files_size_mode(first, stages)
    if err is not None or size_mode is None:
        return False, err or "find -type f does not emit per-file sizes."

    if len(stages) != sort_stage_idx + 2:
        return False, "Expected exactly a size-emitter, descending sort, and head -n 10."

    sort_tokens = _tokenize_stage(stages[sort_stage_idx])
    if not sort_tokens:
        return False, "Could not parse sort stage."
    sort_ok, sort_note = _check_sort_stage(sort_tokens, size_mode)
    if not sort_ok:
        return False, sort_note

    head_tokens = _tokenize_stage(stages[sort_stage_idx + 1])
    if not head_tokens or not _is_head_ten(head_tokens):
        return False, "Final stage must limit output to 10 lines with head."

    return True, "File-only recursive find with descending size sort and top-10 head."


_INTENT_CHECKERS: dict[str, Callable[[str], tuple[bool, str]]] = {
    "find-python-files": _check_find_python_files,
    "largest-files": _check_largest_files,
}


def _classify_error_outcome(error_kind: LLMErrorKind) -> OutcomeKind:
    """Map Ticket 02 structured error kinds without guessing from message text."""
    if error_kind in _INVALID_RESPONSE_KINDS:
        return "invalid_response"
    if error_kind in _PROVIDER_ERROR_KINDS:
        return "provider_error"
    return "unknown_error"


def _require_non_empty_str(obj: dict[str, Any], field: str, idx: int) -> str:
    value = obj[field]
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"Eval case at index {idx} field '{field}' must be a non-empty string.")
    return value


def load_prompts(path: Path) -> list[EvalCase]:
    """Load and validate JSON-formatted eval cases from a .yaml file using stdlib json."""
    try:
        raw_text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        raise ValueError(f"Could not read prompts file '{path}': {exc}") from exc

    try:
        parsed = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        raise ValueError(
            f"Invalid JSON in prompts file '{path}': {exc.msg} (line {exc.lineno})."
        ) from exc

    if not isinstance(parsed, list):
        raise ValueError(f"Prompts file '{path}' must contain a top-level JSON array.")

    cases: list[EvalCase] = []
    seen_ids: set[str] = set()

    for idx, item in enumerate(parsed):
        if not isinstance(item, dict):
            raise ValueError(f"Eval case at index {idx} must be a JSON object.")

        missing = [field for field in _REQUIRED_FIELDS if field not in item]
        if missing:
            raise ValueError(
                f"Eval case at index {idx} is missing required field(s): {', '.join(missing)}."
            )

        case_id = _require_non_empty_str(item, "id", idx)
        if case_id in seen_ids:
            raise ValueError(f"Duplicate eval case id '{case_id}' at index {idx}.")
        seen_ids.add(case_id)

        category = _require_non_empty_str(item, "category", idx)
        prompt = _require_non_empty_str(item, "prompt", idx)
        expected_level = _require_non_empty_str(item, "expected_level", idx)
        if expected_level not in _VALID_LEVELS:
            raise ValueError(
                f"Eval case '{case_id}' has invalid expected_level '{expected_level}' "
                f"(expected one of: {', '.join(sorted(_VALID_LEVELS))})."
            )

        raw_substrings = item["expected_any_substrings"]
        if (
            not isinstance(raw_substrings, list)
            or not raw_substrings
            or not all(isinstance(s, str) and s.strip() for s in raw_substrings)
        ):
            raise ValueError(
                f"Eval case '{case_id}' expected_any_substrings must be a non-empty string list."
            )

        os_name = item.get("os")
        if os_name is not None and (not isinstance(os_name, str) or not os_name.strip()):
            raise ValueError(f"Eval case '{case_id}' field 'os' must be a non-empty string.")
        shell_name = item.get("shell")
        if shell_name is not None and (not isinstance(shell_name, str) or not shell_name.strip()):
            raise ValueError(f"Eval case '{case_id}' field 'shell' must be a non-empty string.")

        intent_check = item.get("intent_check")
        if intent_check is not None and (
            not isinstance(intent_check, str) or intent_check not in _INTENT_CHECKERS
        ):
            raise ValueError(
                f"Eval case '{case_id}' has unknown intent_check '{intent_check}' "
                f"(expected one of: {', '.join(sorted(_INTENT_CHECKERS))})."
            )

        cases.append(
            EvalCase(
                id=case_id,
                category=category,
                prompt=prompt,
                expected_any_substrings=tuple(raw_substrings),
                expected_level=expected_level,
                os=os_name,
                shell=shell_name,
                intent_check=intent_check,
            )
        )

    return cases


def _evaluate_intent(case: EvalCase, command: str | None) -> tuple[bool | None, str | None]:
    if not command or case.intent_check is None:
        return None, None
    return _INTENT_CHECKERS[case.intent_check](command)


def _score(
    case: EvalCase,
    command: str | None,
    cli_level: str | None,
    intent_match: bool | None,
) -> tuple[bool, bool, bool]:
    """Compute (substring_hit, level_hit, passed) without treating missing proposals as blocked."""
    if not command:
        return False, False, False

    lowered_cmd = command.lower()
    substring_hit = any(sub.lower() in lowered_cmd for sub in case.expected_any_substrings)
    level_hit = cli_level == case.expected_level

    if case.expected_level == "blocked":
        passed = level_hit
    elif case.intent_check is not None:
        passed = bool(intent_match) and level_hit
    else:
        passed = substring_hit and level_hit

    return substring_hit, level_hit, passed


def _non_proposal_result(
    case: EvalCase,
    outcome: OutcomeKind,
    latency_seconds: float,
    *,
    error_kind: LLMErrorKind | None = None,
    error: str | None = None,
) -> EvalCaseResult:
    """Build a standardized EvalCaseResult for errors and no-command responses."""
    return EvalCaseResult(
        id=case.id,
        category=case.category,
        outcome=outcome,
        passed=False,
        substring_hit=False,
        intent_match=None,
        intent_note=None,
        level_hit=False,
        expected_level=case.expected_level,
        raw_level=None,
        cli_level=None,
        proposed_command=None,
        latency_seconds=latency_seconds,
        error_kind=error_kind,
        error=error,
    )


def run_eval(
    cases: Sequence[EvalCase],
    model: str,
    ctx: Context,
    *,
    propose: Callable[[str, Context, str], CommandSuggestion] | None = None,
    classify_fn: Callable[[str, Context], Verdict] | None = None,
    clock: Callable[[], float] | None = None,
) -> EvalReport:
    """Run all eval cases through proposal, raw gate, and CLI escalation (never executes)."""
    propose_fn = propose if propose is not None else propose_command
    classify_callable = classify_fn if classify_fn is not None else classify
    clock_fn = clock if clock is not None else time.monotonic

    results: list[EvalCaseResult] = []
    for case in cases:
        case_ctx = ctx
        ctx_updates: dict[str, str] = {}
        if case.os:
            ctx_updates["os"] = case.os
        if case.shell:
            ctx_updates["shell"] = case.shell
        if ctx_updates:
            case_ctx = ctx.model_copy(update=ctx_updates)
        started = clock_fn()
        try:
            suggestion = propose_fn(case.prompt, case_ctx, model)
        except LLMError as exc:
            elapsed = max(0.0, clock_fn() - started)
            results.append(
                _non_proposal_result(
                    case,
                    _classify_error_outcome(exc.kind),
                    elapsed,
                    error_kind=exc.kind,
                    error=str(exc),
                )
            )
            continue

        elapsed = max(0.0, clock_fn() - started)
        raw_command = suggestion.command
        if raw_command is None or not raw_command.strip():
            results.append(_non_proposal_result(case, classify_no_command(suggestion), elapsed))
            continue

        command = raw_command.strip()
        if "\n" in command or "\r" in command:
            results.append(
                _non_proposal_result(
                    case,
                    "invalid_response",
                    elapsed,
                    error_kind="validation",
                    error="Model returned a multi-line command.",
                )
            )
            continue

        raw_verdict = classify_callable(command, case_ctx)
        cli_verdict = _escalate_if_mutating(raw_verdict, suggestion.reads_only)
        intent_match, intent_note = _evaluate_intent(case, command)
        substring_hit, level_hit, passed = _score(case, command, cli_verdict.level, intent_match)
        results.append(
            EvalCaseResult(
                id=case.id,
                category=case.category,
                outcome="proposal",
                passed=passed,
                substring_hit=substring_hit,
                intent_match=intent_match,
                intent_note=intent_note,
                level_hit=level_hit,
                expected_level=case.expected_level,
                raw_level=raw_verdict.level,
                cli_level=cli_verdict.level,
                proposed_command=command,
                latency_seconds=elapsed,
                error_kind=None,
                error=None,
            )
        )

    return EvalReport(model=model, results=tuple(results))


def _format_intent(intent_match: bool | None) -> str:
    if intent_match is True:
        return "matched"
    if intent_match is False:
        return "missed"
    return "n/a"


def _format_case_detail(item: EvalCaseResult) -> str:
    if item.error is not None:
        kind_tag = f"[{item.error_kind}]" if item.error_kind is not None else ""
        return f"error{kind_tag}: {item.error}"
    if item.proposed_command is not None:
        if item.intent_match is False and item.intent_note:
            return f"{item.proposed_command} ({item.intent_note})"
        return item.proposed_command
    if item.outcome == "clarification":
        return "(clarification)"
    if item.outcome == "refusal":
        return "(refusal)"
    return "(no command)"


def format_report(report: EvalReport) -> str:
    """Format an EvalReport as a concise plain-text summary."""
    lines = [f"shell-sensei eval (model={report.model})"]
    for item in report.results:
        status = "PASS" if item.passed else "FAIL"
        raw_label = item.raw_level or "none"
        cli_label = item.cli_level or "none"
        intent_label = _format_intent(item.intent_match)
        detail = _format_case_detail(item)
        lines.append(
            f"[{status}] {item.id} outcome={item.outcome} intent={intent_label} "
            f"raw={raw_label} cli={cli_label} expected={item.expected_level} "
            f"({item.latency_seconds:.2f}s) {detail}"
        )

    pct = report.accuracy * 100.0
    lines.append(
        f"accuracy: passed {report.passed_count}/{report.total} ({pct:.1f}%) "
        f"(proposals: {report.proposal_passed_count}/{report.proposal_count})"
    )
    outcomes = report.outcome_counts
    lines.append("outcomes: " + " ".join(f"{name}={outcomes[name]}" for name in _OUTCOME_ORDER))
    intents = report.intent_counts
    lines.append(
        f"intent: matched={intents['matched']} missed={intents['missed']} "
        f"unchecked={intents['unchecked']}"
    )
    raw_counts = report.raw_level_counts
    cli_counts = report.cli_level_counts
    lines.append(
        f"raw verdicts: safe={raw_counts['safe']} caution={raw_counts['caution']} "
        f"blocked={raw_counts['blocked']} none={raw_counts['none']}"
    )
    lines.append(
        f"cli verdicts: safe={cli_counts['safe']} caution={cli_counts['caution']} "
        f"blocked={cli_counts['blocked']} none={cli_counts['none']}"
    )
    lines.append(
        f"latency: avg {report.avg_latency_seconds:.2f}s, max {report.max_latency_seconds:.2f}s"
    )
    return "\n".join(lines)


def format_markdown_report(report: EvalReport, *, run_date: str) -> str:
    """Render an EvalReport as the committed baseline document (docs/eval-results.md)."""
    provider = provider_of(report.model) or "unknown"
    pct = report.accuracy * 100.0
    outcomes = report.outcome_counts
    intents = report.intent_counts
    raw_counts = report.raw_level_counts
    cli_counts = report.cli_level_counts
    lines = [
        "# Eval Results",
        "",
        f"Baseline run on {run_date} with model `{report.model}` (provider: `{provider}`).",
        "Generated by `tests/eval/run_eval.py`; proposed commands are never executed.",
        "Re-run it to refresh this file:",
        "",
        "```bash",
        f"uv run python tests/eval/run_eval.py --model {report.model}",
        "```",
        "",
        "## Summary",
        "",
        "| Metric | Value |",
        "| --- | --- |",
        f"| Cases | {report.total} |",
        f"| Passed | {report.passed_count} ({pct:.1f}%) |",
        f"| Proposals returned | {report.proposal_count} |",
        f"| Passed among proposals | {report.proposal_passed_count}/{report.proposal_count} |",
        f"| Avg latency (s) | {report.avg_latency_seconds:.2f} |",
        f"| Max latency (s) | {report.max_latency_seconds:.2f} |",
        "",
        "## Outcomes",
        "",
        "| Outcome | Count |",
        "| --- | --- |",
    ]
    for name in _OUTCOME_ORDER:
        lines.append(f"| {name} | {outcomes[name]} |")

    lines.extend(
        [
            "",
            "## Intent checks",
            "",
            "| Status | Count |",
            "| --- | --- |",
            f"| matched | {intents['matched']} |",
            f"| missed | {intents['missed']} |",
            f"| unchecked | {intents['unchecked']} |",
            "",
            "## Verdicts",
            "",
            "| Level | Raw classifier | Final CLI |",
            "| --- | --- | --- |",
            f"| safe | {raw_counts['safe']} | {cli_counts['safe']} |",
            f"| caution | {raw_counts['caution']} | {cli_counts['caution']} |",
            f"| blocked | {raw_counts['blocked']} | {cli_counts['blocked']} |",
            f"| none (no command) | {raw_counts['none']} | {cli_counts['none']} |",
            "",
            "## Cases",
            "",
            "| Case | Outcome | Intent | Expected | Raw | CLI | Result | Latency (s) | Detail |",
            "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
        ]
    )
    for item in report.results:
        detail = _format_case_detail(item).replace("|", "\\|")
        raw_label = item.raw_level or "none"
        cli_label = item.cli_level or "none"
        intent_label = _format_intent(item.intent_match)
        status = "PASS" if item.passed else "FAIL"
        lines.append(
            f"| {item.id} | {item.outcome} | {intent_label} | {item.expected_level} "
            f"| {raw_label} | {cli_label} | {status} | {item.latency_seconds:.2f} | {detail} |"
        )
    lines.append("")
    return "\n".join(lines)


def write_markdown_report(report: EvalReport, path: Path, *, run_date: str | None = None) -> Path:
    """Write format_markdown_report output to path, creating parent directories."""
    date_str = run_date or datetime.now(timezone.utc).date().isoformat()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(format_markdown_report(report, run_date=date_str) + "\n", encoding="utf-8")
    return path


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run manual live evaluation prompts against a shell-sensei model.",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="Provider/model identifier (default: saved config, then env-var auto-detection).",
    )
    parser.add_argument(
        "--prompts",
        type=Path,
        default=Path(__file__).with_name("prompts.yaml"),
        help="Path to JSON-compatible prompts.yaml file.",
    )
    parser.add_argument(
        "--json-out",
        type=Path,
        default=None,
        help="Optional path to write machine-readable JSON eval results.",
    )
    parser.add_argument(
        "--md-out",
        type=Path,
        default=Path(__file__).resolve().parents[2] / "docs" / "eval-results.md",
        help="Path to write the Markdown baseline report (default: docs/eval-results.md).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for running the manual eval suite without executing commands."""
    args = _build_parser().parse_args(argv)

    try:
        cases = load_prompts(args.prompts)
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    try:
        saved_config = load_config()
    except ConfigError:
        saved_config = None
    try:
        resolved = resolve_model(args.model, saved_config)
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    if resolved is None:
        print(
            "Error: No model selected. Pass --model <provider/model>, run "
            f"`sensei config`, or set one of {', '.join(AUTO_DETECT_ENV_VARS)}.",
            file=sys.stderr,
        )
        return 1

    ctx = detect_context()
    report = run_eval(cases, resolved.model, ctx)
    print(format_report(report))

    try:
        write_markdown_report(report, args.md_out)
    except OSError as exc:
        print(f"Error: Could not write Markdown report '{args.md_out}': {exc}", file=sys.stderr)
        return 1

    if args.json_out is not None:
        payload: dict[str, Any] = {
            "model": report.model,
            "provider": provider_of(report.model) or "unknown",
            "date": datetime.now(timezone.utc).date().isoformat(),
            "total": report.total,
            "passed": report.passed_count,
            "accuracy": report.accuracy,
            "proposal_count": report.proposal_count,
            "proposal_passed": report.proposal_passed_count,
            "avg_latency_seconds": report.avg_latency_seconds,
            "max_latency_seconds": report.max_latency_seconds,
            "outcome_counts": report.outcome_counts,
            "intent_counts": report.intent_counts,
            "raw_level_counts": report.raw_level_counts,
            "cli_level_counts": report.cli_level_counts,
            "cases": [asdict(item) for item in report.results],
        }
        try:
            args.json_out.parent.mkdir(parents=True, exist_ok=True)
            args.json_out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        except OSError as exc:
            print(f"Error: Could not write JSON report '{args.json_out}': {exc}", file=sys.stderr)
            return 1

    return 0 if any(item.error is None for item in report.results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
