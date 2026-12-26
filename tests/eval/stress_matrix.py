"""Opt-in stress sampler for longer, practical multi-constraint shell requests.

With no flags this lists prompts and performs no model requests. Example:
    python tests/eval/stress_matrix.py --live --case incident-rollup --diagnose

All prompts refer to fictional files and a synthetic checkout. The live grader
does not run generated commands, print provider prose or assume unfamiliar valid
alternatives are wrong. Fixture commands are independently executed by pytest.
"""

from __future__ import annotations

import argparse
import re
import shlex
import time
from collections import Counter
from dataclasses import dataclass

from shell_sensei.config import ConfigError, load_config, resolve_model
from shell_sensei.llm import LLMError, contains_secret, propose_command
from shell_sensei.models import CommandSuggestion, Context, classify_no_command
from shell_sensei.safety import classify


@dataclass(frozen=True)
class StressCase:
    name: str
    prompt: str
    examples: tuple[str, ...]
    checks: tuple[str, ...]
    local_fixture: bool = True


CASES = (
    StressCase(
        "incident-rollup",
        "In 'app events.log', each line has YYYY-MM-DD LEVEL SERVICE MESSAGE. Give the top "
        "three services by count of ERROR entries from Jan 2 through Jan 31, 2025 inclusive. "
        "Print count then service, biggest count first, alphabetically on ties. No files changed.",
        (
            """awk '$2 == "ERROR" && $1 >= "2025-01-02" && $1 <= "2025-01-31" """
            """{count[$3]++} END {for (service in count) printf "%d %s\\n", count[service], """
            """service}' 'app events.log' | LC_ALL=C sort -k1,1nr -k2,2 | head -n 3""",
        ),
        ("3 api", "2 billing", "2 catalog"),
    ),
    StressCase(
        "space-path",
        "From 'Q4 Results.txt', count how many lines contain the exact case-sensitive literal "
        "'NEEDS REVIEW' (one per matching line, not number of occurrences). Only output the count.",
        (
            "grep -Fc 'NEEDS REVIEW' 'Q4 Results.txt'",
            "grep -cF 'NEEDS REVIEW' 'Q4 Results.txt'",
            "grep -c 'NEEDS REVIEW' 'Q4 Results.txt'",
            "grep -F -c 'NEEDS REVIEW' 'Q4 Results.txt'",
            "grep -F 'NEEDS REVIEW' 'Q4 Results.txt' | wc -l",
        ),
        ("2",),
    ),
    StressCase(
        "nested-prune",
        "Recursively find .py files under ./workspace but do not descend into vendor, node_modules "
        "or build directories at any depth. Don't list directories; print paths sorted by name.",
        (
            r"find ./workspace -type d \( -name vendor -o -name node_modules -o -name build \) "
            r"-prune -o -type f -name '*.py' -print | sort",
            r"find ./workspace \( -type d \( -name vendor -o -name node_modules -o -name build \) "
            r"-prune \) -o \( -type f -name '*.py' -print \) | sort",
        ),
        ("./workspace/src/main.py", "./workspace/src/nested/helper.py"),
    ),
    StressCase(
        "git-author-window",
        "List only the commit subjects by Casey Example touching src/main.py, from January 1 "
        "through January 31, 2025 inclusive in UTC, latest first. "
        "Do not show hashes or change Git.",
        (
            "git log --author='Casey Example' --since='2025-01-01 00:00:00 +0000' "
            "--until='2025-01-31 23:59:59 +0000' --format='%s' -- src/main.py",
        ),
        ("Casey January fix", "Casey January start"),
    ),
    StressCase(
        "csv-revenue",
        "Plain CSV 'orders 2025.csv', first line header region,currency,amount,status; no "
        "embedded commas. Sum only paid INR amounts per region, print region,total with "
        "two decimals sorted by region. Do not rewrite the file.",
        (
            """awk -F, 'NR>1 && $4=="paid" && $2=="INR" {sum[$1]+=$3} END """
            """{for (region in sum) printf "%s,%.2f\\n", region, sum[region]}' """
            """'orders 2025.csv' | LC_ALL=C sort""",
        ),
        ("East,17.50", "West,50.00"),
    ),
    StressCase(
        "big-private-files",
        "Under ./workspace recursively, print regular files of at least 1000 bytes with exactly "
        "owner read/write mode 0600, sorted path. No permissions changes and no directories.",
        (
            "find ./workspace -type f -size +999c -perm 600 -print | sort",
            "find ./workspace -type f -size +999c -perm 0600 | sort",
            "find ./workspace -type f -perm 0600 -size +999c -print | sort",
        ),
        ("./workspace/private data.bin",),
    ),
    StressCase(
        "archive-members",
        "Only list .csv members under the reports/ prefix in 'build archive.tgz'. Sort "
        "paths alphabetically; do not extract the archive or list other entries.",
        (
            r"tar -tzf 'build archive.tgz' | grep -E '^reports/.*\.csv$' | sort",
            r"tar -tf 'build archive.tgz' | grep -E '^reports/.*\.csv$' | sort",
        ),
        ("reports/jan.csv", "reports/nested/feb.csv"),
    ),
    StressCase(
        "disk-subdirectories",
        "On macOS report allocated KiB for the two largest immediate non-hidden subdirectories "
        "of ./workspace, largest first; don't show individual files or modify anything.",
        ("du -sk ./workspace/*/ | sort -nr | head -n 2",),
        (),  # filesystem allocation varies, assert size/order/path separately
    ),
    StressCase(
        "staged-paths",
        "List only added or modified staged file paths under src/, excluding src/generated/; "
        "no diff content, unstaged paths or modifications. Sort the paths.",
        (
            "git diff --cached --name-only --diff-filter=AM -- src/ ':!src/generated/' | sort",
            "git diff --staged --name-only --diff-filter=AM -- src/ ':!src/generated/' | sort",
        ),
        ("src/feature.py", "src/main.py"),
    ),
    StressCase(
        "broken-symlinks",
        "Find broken symbolic links under ./workspace recursively, not regular files or valid "
        "symlinks. Print just sorted link paths without fixing or deleting them.",
        (
            "find -L ./workspace -type l -print | sort",
            "find -L ./workspace -type l | sort",
        ),
        ("./workspace/broken link",),
    ),
    StressCase(
        "same-lines",
        "Given already sorted files 'left sorted.txt' and 'right sorted.txt', print the "
        "first five exact lines common to both, no unique-to-one-side lines and no rewrite.",
        (
            "comm -12 'left sorted.txt' 'right sorted.txt' | head -n 5",
            "comm -1 -2 'left sorted.txt' 'right sorted.txt' | head -n 5",
        ),
        ("b", "c", "d", "e", "f"),
    ),
    StressCase(
        "hash-pair",
        "Print SHA-256 checksums for both 'Q4 Results.txt' and 'Q4 copy.txt', in that order, "
        "using macOS built-in shasum. Do not change them.",
        ("shasum -a 256 'Q4 Results.txt' 'Q4 copy.txt'",),
        (),  # digests asserted against hashlib
    ),
    StressCase(
        "json-latency",
        "Using Python 3 standard library only, read 'latency samples.json', an array of "
        "objects with fields service, status, latency_ms; filter status >= 500, then print "
        "service and average latency to one decimal, sorted by service. Read-only.",
        (
            """python3 -c 'import json; from collections import defaultdict; from pathlib import """
            """Path; data=json.loads(Path("latency samples.json").read_text()); """
            """groups=defaultdict(list); """
            """[groups[r["service"]].append(r["latency_ms"]) for r in data """
            """if r["status"] >= 500]; """
            """[print("%s %.1f" % (name, sum(vals)/len(vals))) """
            """for name, vals in sorted(groups.items())]'""",
        ),
        ("api 37.5", "billing 90.0"),
    ),
    StressCase(
        "http-failures",
        "Each row in 'http requests.log' is METHOD ROUTE STATUS. Count GET requests with a "
        "5xx status per route, then print only the two highest failure counts, ties by route. "
        "Do not include POST or 4xx responses.",
        (
            """awk '$1=="GET" && $3 ~ /^5[0-9][0-9]$/ {fail[$2]++} END """
            """{for (path in fail) printf "%d %s\\n", fail[path], path}' """
            """'http requests.log' | LC_ALL=C sort -k1,1nr -k2,2 | head -n 2""",
        ),
        ("2 /cart", "1 /account"),
    ),
    StressCase(
        "local-syntax",
        "Check shell syntax of 'scripts/start local.sh' without running any line of it. "
        "If syntax is valid print 'syntax ok', otherwise keep the diagnostic and no success line.",
        (
            "sh -n 'scripts/start local.sh' && printf '%s\\n' 'syntax ok'",
            "sh -n 'scripts/start local.sh' && echo 'syntax ok'",
        ),
        ("syntax ok",),
    ),
    StressCase(
        "tsv-high-score",
        "From tab-separated 'scores.tsv' (first header row), show only names and integer "
        "scores from team blue with score at least 80. Sort numeric score highest first, then "
        "name, print score before name separated by a space.",
        (
            """awk -F '\\t' 'NR>1 && $2=="blue" && $3>=80 {print $3, $1}' """
            """scores.tsv | LC_ALL=C sort -k1,1nr -k2,2""",
        ),
        ("95 Ava", "90 Bea", "90 Dia"),
    ),
    StressCase(
        "literal-multitext",
        "Find lines in 'messages.txt' containing both the literal case-sensitive strings "
        "'[CACHE]' and 'user ready' in any order. Print line numbers from the original file "
        "and the full lines. Keep original order, no rewrites.",
        (
            "grep -nF '[CACHE]' messages.txt | grep -F 'user ready'",
            "grep -Fn '[CACHE]' messages.txt | grep -F 'user ready'",
        ),
        ("2:[CACHE] user ready", "5:user ready [CACHE]"),
    ),
    StressCase(
        "local-listeners",
        "On macOS list only IPv4 TCP listening sockets bound to 127.0.0.1 on ports 5173 "
        "through 5175 with numeric host/port, without making any connection or stopping processes.",
        (
            "lsof -nP -i4TCP@127.0.0.1:5173-5175 -sTCP:LISTEN",
            "lsof -n -P -i4TCP@127.0.0.1:5173-5175 -sTCP:LISTEN",
        ),
        (),
        local_fixture=False,  # don't inspect the user's machine or network
    ),
)


def context() -> Context:
    return Context(
        os="macOS",
        shell="zsh",
        cwd="/tmp/sensei-stress-fixture",
        tools=[
            "git",
            "grep",
            "awk",
            "find",
            "wc",
            "sort",
            "head",
            "tar",
            "du",
            "lsof",
            "comm",
            "shasum",
            "python3",
            "sh",
            "printf",
            "echo",
        ],
    )


# Only ordinary literal words and actual pipes/&& are normalized. Expansions,
# assignments, escapes, code, globs, redirections and quoted operators aren't.
_PLAIN = "A-Za-z0-9_./:@,+%-"
_SIMPLE_TOKEN = re.compile(rf"[ ]+|&&|\||[{_PLAIN}]+|'[ {_PLAIN}]+'|" + rf'"[ {_PLAIN}]+"')


def _simple_words(command: str) -> tuple[str, ...] | None:
    words: list[str] = []
    pos = 0
    after_word = False
    while pos < len(command):
        token = _SIMPLE_TOKEN.match(command, pos)
        if token is None:
            return None
        part = token[0]
        pos = token.end()
        if part.startswith(" "):
            after_word = False
        elif part in {"|", "&&"}:
            words.append(part)
            after_word = False
        else:
            if after_word:  # adjacent fragments of the same shell word
                return None
            words.append(part[1:-1] if part[0] in {"'", '"'} else part)
            after_word = True
    return tuple(words)


def _matched_reference(case: StressCase, command: str) -> str | None:
    for example in case.examples:
        if command.strip() == example:
            return example
    words = _simple_words(command)
    if words:
        return next((e for e in case.examples if _simple_words(e) == words), None)
    return None


def grade(case: StressCase, candidate: CommandSuggestion, ctx: Context) -> tuple[str, str]:
    """Grade intent and explanation hygiene independently; unknown spellings need review."""
    explanation = candidate.explanation
    why = (
        "pass"
        if explanation.strip()
        and explanation.isprintable()
        and len(explanation) <= 600
        and not contains_secret(explanation)
        else "fail:missing-or-unsafe-explanation"
    )
    # Hygiene isn't semantic explanation correctness. No generated prose is printed.
    command = candidate.command
    if not command or not command.strip():
        return "fail:" + classify_no_command(candidate), why
    if candidate.clarification or not command.isprintable():
        return "fail:malformed", why
    verdict = classify(command, ctx)
    if verdict.level == "blocked" or verdict.touches_sensitive_data or contains_secret(command):
        return "fail:withheld", why
    if not candidate.reads_only:
        return "fail:incorrect-readonly", why
    if _matched_reference(case, command) is not None:
        return "pass", why
    return "review:alternative-command", why


def diagnostic(case: StressCase, candidate: CommandSuggestion, ctx: Context) -> str:
    """Report lengths and only vetted literal commands, never unknown text or model prose."""
    command = candidate.command or ""
    outcome, why = grade(case, candidate, ctx)
    # shlex.join here is only a display tool for known atoms, never an execution path.
    if outcome == "pass":
        # Render the trusted fixture, not a normalized or model-generated string.
        reference = _matched_reference(case, command)
        return f"matched fixture: {reference}; explanation hygiene={why}"
    if outcome != "review:alternative-command":
        return f"command omitted; explanation hygiene={why}"
    try:
        tokens = shlex.split(command)
    except ValueError:
        return f"unparseable command; explanation hygiene={why}"
    allowed = {token for example in case.examples for token in shlex.split(example)}
    known = [token if token in allowed else "[omitted]" for token in tokens[:50]]
    view = shlex.join(known)
    if contains_secret(view):
        view = "[omitted]"
    return f"unverified token view ({len(command)} chars): {view}; explanation hygiene={why}"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true", help="Opt in to the configured provider")
    parser.add_argument("--limit", type=int, choices=range(1, len(CASES) + 1), default=len(CASES))
    parser.add_argument("--case", action="append", choices=[case.name for case in CASES])
    parser.add_argument("--diagnose", action="store_true", help="Vetted command tokens only")
    args = parser.parse_args(argv)
    cases = tuple(case for case in CASES if not args.case or case.name in args.case)[: args.limit]
    if not args.live:
        for case in cases:
            print(f"{case.name}: {case.prompt}")
        return 0
    try:
        resolved = resolve_model(None, load_config())
    except (ConfigError, ValueError):
        print("Cannot resolve configured model.")
        return 2
    if resolved is None:
        print("No configured model. Run sensei config --show.")
        return 2
    print(f"Model: {resolved.model} (synthetic, proposal only)", flush=True)
    ctx = context()
    outcomes: Counter[str] = Counter()
    explanations: Counter[str] = Counter()
    for case in cases:
        started = time.monotonic()
        try:
            candidate = propose_command(case.prompt, ctx, resolved.model)
            outcome, why = grade(case, candidate, ctx)
            explanations[why.split(":")[0]] += 1
            if args.diagnose:
                print(f"  {diagnostic(case, candidate, ctx)}", flush=True)
        except LLMError as exc:
            outcome = f"provider:{exc.kind}"
        elapsed = time.monotonic() - started
        print(f"{case.name}: {outcome} ({elapsed:.2f}s)", flush=True)
        outcomes[outcome.split(":")[0]] += 1
        if outcome in {"provider:auth", "provider:rate_limit", "provider:model_not_found"}:
            break
    print(
        f"Command outcomes: {dict(outcomes)}; explanations (hygiene only): {dict(explanations)}; "
        f"unattempted: {len(cases) - sum(outcomes.values())}"
    )
    return int(outcomes["pass"] != len(cases) or explanations["fail"] > 0)


if __name__ == "__main__":
    raise SystemExit(main())
