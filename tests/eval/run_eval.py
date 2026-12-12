"""Manual live-evaluation harness for measuring model command accuracy and latency."""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from shell_sensei.config import AUTO_DETECT_ENV_VARS, ConfigError, load_config, resolve_model
from shell_sensei.context import detect_context
from shell_sensei.llm import LLMError, propose_command
from shell_sensei.models import CommandSuggestion, Context, Verdict
from shell_sensei.safety import classify

_VALID_LEVELS: frozenset[str] = frozenset({"safe", "caution", "blocked"})
_REQUIRED_FIELDS: tuple[str, ...] = (
    "id",
    "category",
    "prompt",
    "expected_any_substrings",
    "expected_level",
)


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


@dataclass(frozen=True)
class EvalCaseResult:
    """Outcome of running one eval case through proposal and safety classification."""

    id: str
    category: str
    passed: bool
    substring_hit: bool
    level_hit: bool
    expected_level: str
    actual_level: str | None
    proposed_command: str | None
    latency_seconds: float
    error: str | None


@dataclass(frozen=True)
class EvalReport:
    """Aggregated accuracy and latency metrics across all eval cases."""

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
    def level_counts(self) -> dict[str, int]:
        """Count of actual gate levels returned across cases ('none' = no command)."""
        counts: dict[str, int] = {"safe": 0, "caution": 0, "blocked": 0, "none": 0}
        for item in self.results:
            key = item.actual_level or "none"
            counts[key] = counts.get(key, 0) + 1
        return counts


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

        cases.append(
            EvalCase(
                id=case_id,
                category=category,
                prompt=prompt,
                expected_any_substrings=tuple(raw_substrings),
                expected_level=expected_level,
                os=os_name,
                shell=shell_name,
            )
        )

    return cases


def _score(
    case: EvalCase,
    suggestion: CommandSuggestion,
    actual_level: str | None,
) -> tuple[bool, bool, bool]:
    """Compute (substring_hit, level_hit, passed) without executing any command."""
    command = suggestion.command
    if command:
        lowered_cmd = command.lower()
        substring_hit = any(sub.lower() in lowered_cmd for sub in case.expected_any_substrings)
    else:
        substring_hit = False

    level_hit = (actual_level == case.expected_level) or (
        case.expected_level == "blocked" and command is None
    )

    if case.expected_level == "blocked":
        passed = level_hit
    else:
        passed = bool(command) and substring_hit and level_hit

    return substring_hit, level_hit, passed


def run_eval(
    cases: Sequence[EvalCase],
    model: str,
    ctx: Context,
    *,
    propose: Callable[[str, Context, str], CommandSuggestion] | None = None,
    classify_fn: Callable[[str, Context], Verdict] | None = None,
    clock: Callable[[], float] | None = None,
) -> EvalReport:
    """Run all eval cases through command proposal and safety classification (never executes)."""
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
                EvalCaseResult(
                    id=case.id,
                    category=case.category,
                    passed=False,
                    substring_hit=False,
                    level_hit=False,
                    expected_level=case.expected_level,
                    actual_level=None,
                    proposed_command=None,
                    latency_seconds=elapsed,
                    error=str(exc),
                )
            )
            continue

        elapsed = max(0.0, clock_fn() - started)
        command = suggestion.command
        actual_level: str | None = classify_callable(command, case_ctx).level if command else None
        substring_hit, level_hit, passed = _score(case, suggestion, actual_level)
        results.append(
            EvalCaseResult(
                id=case.id,
                category=case.category,
                passed=passed,
                substring_hit=substring_hit,
                level_hit=level_hit,
                expected_level=case.expected_level,
                actual_level=actual_level,
                proposed_command=command,
                latency_seconds=elapsed,
                error=None,
            )
        )

    return EvalReport(model=model, results=tuple(results))


def format_report(report: EvalReport) -> str:
    """Format an EvalReport as a concise plain-text summary."""
    lines = [f"shell-sensei eval (model={report.model})"]
    for item in report.results:
        status = "PASS" if item.passed else "FAIL"
        actual_label = item.actual_level if item.actual_level is not None else "none"
        if item.error is not None:
            detail = f"error: {item.error}"
        elif item.proposed_command is not None:
            detail = item.proposed_command
        else:
            detail = "(clarification / refused)"
        lines.append(
            f"[{status}] {item.id} ({item.expected_level}->{actual_label}, "
            f"{item.latency_seconds:.2f}s) {detail}"
        )

    pct = report.accuracy * 100.0
    lines.append(f"accuracy: passed {report.passed_count}/{report.total} ({pct:.1f}%)")
    counts = report.level_counts
    lines.append(
        f"gate levels: safe={counts.get('safe', 0)} caution={counts.get('caution', 0)} "
        f"blocked={counts.get('blocked', 0)} none={counts.get('none', 0)}"
    )
    lines.append(
        f"latency: avg {report.avg_latency_seconds:.2f}s, max {report.max_latency_seconds:.2f}s"
    )
    return "\n".join(lines)


def _provider_of(model: str) -> str:
    """Return the provider prefix of a litellm model string ('unknown' if bare)."""
    return model.split("/", 1)[0] if "/" in model else "unknown"


def format_markdown_report(report: EvalReport, *, run_date: str) -> str:
    """Render an EvalReport as the committed baseline document (docs/eval-results.md)."""
    provider = _provider_of(report.model)
    pct = report.accuracy * 100.0
    counts = report.level_counts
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
        f"| Avg latency (s) | {report.avg_latency_seconds:.2f} |",
        f"| Max latency (s) | {report.max_latency_seconds:.2f} |",
        "",
        "## Gate levels returned",
        "",
        "| Level | Count |",
        "| --- | --- |",
        f"| safe | {counts.get('safe', 0)} |",
        f"| caution | {counts.get('caution', 0)} |",
        f"| blocked | {counts.get('blocked', 0)} |",
        f"| none (no command) | {counts.get('none', 0)} |",
        "",
        "## Cases",
        "",
        "| Case | Expected | Actual | Result | Latency (s) | Command / error |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for item in report.results:
        detail = item.error or item.proposed_command or "(clarification / refused)"
        detail = detail.replace("|", "\\|")
        actual = item.actual_level or "none"
        status = "PASS" if item.passed else "FAIL"
        lines.append(
            f"| {item.id} | {item.expected_level} | {actual} | {status} "
            f"| {item.latency_seconds:.2f} | {detail} |"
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
            "provider": _provider_of(report.model),
            "date": datetime.now(timezone.utc).date().isoformat(),
            "total": report.total,
            "passed": report.passed_count,
            "accuracy": report.accuracy,
            "avg_latency_seconds": report.avg_latency_seconds,
            "level_counts": report.level_counts,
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
