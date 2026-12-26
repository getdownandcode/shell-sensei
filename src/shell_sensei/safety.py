"""Deterministic safety gate for classifying proposed shell commands.

All allowlists, caution triggers, and blocklists live as plain data structures
at the top of this module so contributors can audit and extend them easily.
"""

from __future__ import annotations

import base64
import os
import re
import shlex
from dataclasses import dataclass

from shell_sensei.models import Context, RiskLevel, Verdict

# ---------------------------------------------------------------------------
# Rule tables (plain data structures for easy auditing and extension)
# ---------------------------------------------------------------------------

SAFE_COMMANDS: frozenset[str] = frozenset(
    {
        "ls",
        "pwd",
        "cat",
        "head",
        "tail",
        "wc",
        "du",
        "df",
        "free",
        "uptime",
        "whoami",
        "uname",
        "date",
        "which",
        "echo",
        "sort",
        "uniq",
        "grep",
        "ps",
        "lsof",
        "ss",
        "netstat",
    }
)

SAFE_WINDOWS_COMMANDS: frozenset[str] = frozenset(
    {
        "get-childitem",
        "get-process",
        "get-content",
        "get-psdrive",
        "dir",
        "type",
        "tasklist",
    }
)

SAFE_SUBCOMMANDS: dict[str, frozenset[tuple[str, ...]]] = {
    "git": frozenset(
        {
            ("status",),
            ("log",),
            ("diff",),
            ("show",),
            ("branch",),
            ("remote", "-v"),
        }
    ),
    "docker": frozenset(
        {
            ("ps",),
            ("images",),
            ("system", "df"),
            ("version",),
            ("info",),
            ("inspect",),
            ("logs",),
            ("volume", "ls"),
            ("network", "ls"),
            ("container", "ls"),
            ("image", "ls"),
        }
    ),
    "ip": frozenset(
        {
            ("addr",),
            ("address",),
            ("a",),
        }
    ),
    "code": frozenset({("--list-extensions",)}),
    "pip": frozenset({("list",), ("show",)}),
    "pip3": frozenset({("list",), ("show",)}),
    "npm": frozenset({("list",), ("ls",)}),
    "uv": frozenset({("pip", "list"), ("pip", "show")}),
}

VERSION_FLAGS: frozenset[str] = frozenset({"--version", "-V", "-v"})

VERSION_SAFE_TOOLS: frozenset[str] = frozenset(
    {
        "python",
        "python3",
        "node",
        "npm",
        "uv",
        "pip",
        "pip3",
        "git",
        "docker",
        "code",
        "go",
        "rustc",
        "cargo",
        "ruff",
        "mypy",
        "pytest",
    }
)

FIND_DANGEROUS_FLAGS: frozenset[str] = frozenset({"-delete", "-exec", "-execdir", "-ok", "-okdir"})

GIT_BRANCH_LISTING_FLAGS: frozenset[str] = frozenset(
    {"-a", "--all", "-r", "--remotes", "-v", "-vv", "--verbose", "-l", "--list", "--show-current"}
)

# These otherwise read-oriented utilities have options that open a file for writing.
OUTPUT_FILE_OPTIONS: dict[str, frozenset[str]] = {
    "sort": frozenset({"-o", "--output"}),
    "git": frozenset({"--output"}),
    "find": frozenset({"-fprint", "-fprint0", "-fprintf", "-fls"}),
    "pip": frozenset({"--log"}),
    "pip3": frozenset({"--log"}),
}

# uniq accepts an optional second positional filename as an output target.
UNIQ_VALUE_OPTIONS: frozenset[str] = frozenset({"-f", "-s", "-w"})
UNIQ_LONG_VALUE_OPTIONS: frozenset[str] = frozenset(
    {"--skip-fields", "--skip-chars", "--check-chars"}
)
UNIQ_FLAG_OPTIONS: frozenset[str] = frozenset(
    {
        "--all-repeated",
        "--group",
        "--count",
        "--repeated",
        "--ignore-case",
        "--unique",
        "--zero-terminated",
        "--help",
        "--version",
    }
)
UNIQ_SHORT_FLAGS: frozenset[str] = frozenset("cdiuDz")
SORT_SHORT_OUTPUT_OPTION = re.compile(r"^-[bdfghinMRruVzcsC]*o(.*)$")

# Only recognize unquoted, standalone shell grammar in command position.
_CONDITIONAL_PREFIX = re.compile(r"^(?:(?:if|then|elif|else)(?:\s+|$))+")

IP_MUTATING_ACTIONS: frozenset[str] = frozenset({"add", "del", "delete", "set", "flush", "change"})

CAUTION_COMMANDS: frozenset[str] = frozenset(
    {
        "sudo",
        "rm",
        "mv",
        "cp",
        "kill",
        "pkill",
        "killall",
        "chmod",
        "chown",
        "eval",
        "exec",
        "curl",
        "wget",
    }
)

SHELL_INTERPRETERS: frozenset[str] = frozenset({"sh", "bash", "zsh", "dash", "ksh", "fish"})

# Commands whose occurrences after xargs are recursively classified as inner commands.
XARGS_COMMANDS: frozenset[str] = frozenset(
    {
        "bash",
        "chmod",
        "chown",
        "cp",
        "dd",
        "docker",
        "eval",
        "find",
        "fish",
        "git",
        "mv",
        "node",
        "python",
        "python3",
        "rm",
        "sh",
        "tee",
        "zsh",
    }
)

# Inline-code flags for interpreters whose -c/-e argument runs arbitrary code.
INTERPRETER_INLINE_FLAGS: dict[str, frozenset[str]] = {
    "python": frozenset({"-c"}),
    "python3": frozenset({"-c"}),
    "node": frozenset({"-e", "--eval"}),
    "ruby": frozenset({"-e"}),
    "perl": frozenset({"-e"}),
}

POWERSHELL_INLINE_FLAGS: frozenset[str] = frozenset({"-command", "-c", "-ec", "-encodedcommand"})

# Commands that decode piped/file content; feeding one of these into an
# interpreter in the same pipeline is treated like a downloader pipe.
DECODE_COMMANDS: frozenset[str] = frozenset({"base64", "xxd", "openssl", "uudecode", "basenc"})

# Write targets that are never acceptable destinations for >, >>, tee, cp, mv.
WINDOWS_SYSTEM_WRITE_MARKERS: tuple[str, ...] = (
    "c:\\windows",
    "c:/windows",
    "c:\\program files",
    "c:/program files",
)

PACKAGE_MUTATING_SUBCOMMANDS: dict[str, frozenset[str]] = {
    "pip": frozenset({"install", "uninstall"}),
    "pip3": frozenset({"install", "uninstall"}),
    "npm": frozenset({"install", "i", "uninstall", "remove", "rm"}),
    "brew": frozenset({"install", "uninstall", "reinstall", "upgrade"}),
    "apt": frozenset({"install", "remove", "purge", "upgrade", "dist-upgrade"}),
    "apt-get": frozenset({"install", "remove", "purge", "upgrade", "dist-upgrade"}),
}

BLOCKED_COMMANDS: frozenset[str] = frozenset(
    {
        "shutdown",
        "reboot",
        "halt",
        "poweroff",
        "fdisk",
        "parted",
        "wipefs",
        "diskpart",
        "format-volume",
    }
)

BLOCKED_COMMAND_PREFIXES: tuple[str, ...] = ("mkfs",)

BLOCKED_RM_TARGETS: frozenset[str] = frozenset(
    {
        "/",
        "/*",
        "~",
        "~/",
        "~/*",
        "$home",
        "${home}",
        "$home/*",
        "${home}/*",
        "*",
        ".",
        "..",
        "/etc",
        "/usr",
        "/bin",
        "/sbin",
        "/lib",
        "/lib64",
        "/var",
        "/boot",
        "/dev",
        "/proc",
        "/sys",
        "/root",
        "/system",
        "/applications",
        "/library",
        "/private",
        "/private/etc",
        "/private/var",
    }
)

BLOCKED_SYSTEM_PREFIXES: tuple[str, ...] = (
    "/etc/",
    "/usr/",
    "/bin/",
    "/sbin/",
    "/lib/",
    "/lib64/",
    "/var/",
    "/boot/",
)

BLOCKED_CHMOD_CHOWN_TARGETS: frozenset[str] = frozenset({"/", "/*"})

SYSTEM_WRITE_PREFIXES: tuple[str, ...] = (*BLOCKED_SYSTEM_PREFIXES, "/dev/")

# Redirecting to these sinks discards output without modifying a device or file.
SAFE_WRITE_SINKS: frozenset[str] = frozenset({"/dev/null"})

BLOCKED_PIPE_DOWNLOADERS: frozenset[str] = frozenset({"curl", "wget"})
BLOCKED_PIPE_INTERPRETERS: frozenset[str] = frozenset(
    {
        "sh",
        "bash",
        "zsh",
        "dash",
        "ksh",
        "fish",
        "python",
        "python3",
        "perl",
        "ruby",
        "node",
        "powershell",
        "pwsh",
    }
)

WINDOWS_DRIVE_ROOT_RE = re.compile(r"^(?:[a-z]:)?[\\/]+\*?$", re.IGNORECASE)
FORK_BOMB_PATTERNS: tuple[str, ...] = (":(){", "%0|%0")

# Bare env dumps may print secrets; always treated as sensitive.
SENSITIVE_ENV_COMMANDS: frozenset[str] = frozenset({"env", "printenv"})

# Unfiltered Docker inspection includes Config.Env. These scalar fields do not.
DOCKER_INSPECT_PUBLIC_FORMATS: frozenset[str] = frozenset(
    {"{{.Id}}", "{{.Name}}", "{{.State.Status}}", "{{.State.Running}}", "{{.State.ExitCode}}"}
)


# Substrings (matched case-insensitively against command tokens) marking paths
# whose contents are likely secrets. Any command touching one is at least
# CAUTION and its output is never sent to the LLM for summarization.
SENSITIVE_PATH_MARKERS: tuple[str, ...] = (
    ".env",
    ".ssh",
    ".aws",
    ".gnupg",
    ".git-credentials",
    ".netrc",
    "id_rsa",
    "id_ed25519",
    "id_ecdsa",
    "id_dsa",
    "/etc/shadow",
    "etc/shadow",
    "etc\\shadow",
    "credentials",
    "token.",
    ".token",
    "-token",
    "_token",
    "token-",
    "token_",
    "google/chrome",
    "google\\chrome",
    "chromium",
    "firefox/",
    "firefox\\",
    "mozilla/",
    "mozilla\\",
    "microsoft/edge",
    "microsoft\\edge",
    "safari/",
    "safari\\",
    "keychain",
    ".kube/config",
    ".docker/config.json",
)

_LEVEL_RANK: dict[RiskLevel, int] = {"safe": 0, "caution": 1, "blocked": 2}


@dataclass(frozen=True)
class _Segment:
    raw: str
    via_pipe_from_prev: bool


@dataclass(frozen=True)
class _ScanResult:
    segments: list[_Segment]
    reasons: list[str]
    min_level: RiskLevel
    unclosed: bool
    redirect_targets: list[str]
    substitution_inners: list[str]


@dataclass
class _LexState:
    in_single: bool = False
    in_double: bool = False
    escaped: bool = False

    def consume_quote_or_escape(self, ch: str) -> bool:
        if self.escaped:
            self.escaped = False
            return True
        if ch == "\\" and not self.in_single:
            self.escaped = True
            return True
        if ch == "'" and not self.in_double:
            self.in_single = not self.in_single
            return True
        if ch == '"' and not self.in_single:
            self.in_double = not self.in_double
            return True
        return False


def _worst_level(a: RiskLevel, b: RiskLevel) -> RiskLevel:
    return a if _LEVEL_RANK[a] >= _LEVEL_RANK[b] else b


def _read_redirect_target(command: str, start: int) -> tuple[str | None, int]:
    """Read the redirection target and return the next offset to scan."""
    index = start + (2 if command.startswith(">>", start) else 1)
    while index < len(command) and command[index] in " \t":
        index += 1

    parts: list[str] = []
    while index < len(command):
        char = command[index]
        if char in ("'", '"'):
            closing = command.find(char, index + 1)
            if closing == -1:
                parts.append(command[index + 1 :])
                return "".join(parts), len(command)
            parts.append(command[index + 1 : closing])
            index = closing + 1
        elif char.isspace() or char in "|;&<>":
            break
        else:
            parts.append(char)
            index += 1
    return ("".join(parts) if parts else None), index


def _read_parenthesized_substitution(command: str, start: int) -> tuple[str | None, int]:
    """Collect a substitution body for recursive classification."""
    depth = 1
    index = start
    while index < len(command):
        if command[index] == "(":
            depth += 1
        elif command[index] == ")":
            depth -= 1
            if depth == 0:
                return command[start:index], index + 1
        index += 1
    return None, index


def _scan_command(command: str) -> _ScanResult:
    """Scan a command once for segmentation, redirections, and substitutions."""
    reasons: list[str] = []
    min_level: RiskLevel = "safe"
    compact = re.sub(r"\s+", "", command)
    fork_bomb = any(pat in compact for pat in FORK_BOMB_PATTERNS)

    segments: list[_Segment] = []
    redirect_targets: list[str] = []
    substitution_inners: list[str] = []
    buf: list[str] = []
    main_lex = _LexState()
    redirect_lex = _LexState()
    sub_lex = _LexState()
    via_pipe = False
    main_skip_until = 0
    redirect_skip_until = 0
    sub_skip_until = 0
    sub_active = True
    n = len(command)

    def flush(next_via_pipe: bool) -> None:
        nonlocal via_pipe
        text = "".join(buf).strip()
        buf.clear()
        if text:
            segments.append(_Segment(raw=text, via_pipe_from_prev=via_pipe))
        via_pipe = next_via_pipe

    for i, ch in enumerate(command):
        # Each reader advances past the text it owns while segment splitting
        # still sees the original command.
        if (
            i >= redirect_skip_until
            and not redirect_lex.consume_quote_or_escape(ch)
            and not redirect_lex.in_single
            and not redirect_lex.in_double
            and ch == ">"
        ):
            target, redirect_skip_until = _read_redirect_target(command, i)
            if target is not None:
                redirect_targets.append(target)

        # Command substitution bodies execute even inside double quotes.
        if (
            sub_active
            and i >= sub_skip_until
            and not sub_lex.consume_quote_or_escape(ch)
            and not sub_lex.in_single
        ):
            if ch == "`":
                closing = command.find("`", i + 1)
                if closing == -1:
                    sub_active = False
                else:
                    substitution_inners.append(command[i + 1 : closing])
                    sub_skip_until = closing + 1
            elif ch == "$" and i + 1 < n and command[i + 1] == "(":
                inner, sub_skip_until = _read_parenthesized_substitution(command, i + 2)
                if inner is not None:
                    substitution_inners.append(inner)

        if i < main_skip_until:
            continue

        if main_lex.consume_quote_or_escape(ch):
            buf.append(ch)
            continue

        # Command substitution executes inside double quotes too, only literal in single quotes.
        if not main_lex.in_single and (
            ch == "`" or (ch == "$" and i + 1 < n and command[i + 1] == "(")
        ):
            min_level = _worst_level(min_level, "caution")
            reasons.append("Contains command substitution")

        if not main_lex.in_single and not main_lex.in_double:
            two = command[i : i + 2]
            if two in ("&&", "||"):
                flush(False)
                main_skip_until = i + 2
                continue
            if ch in (";", "\n"):
                flush(False)
                continue
            if ch == "|":
                flush(True)
                continue
            if two == "&>":
                min_level = _worst_level(min_level, "caution")
                reasons.append("Contains output redirection")
                buf.append(two)
                main_skip_until = i + 2
                continue
            if ch == ">":
                min_level = _worst_level(min_level, "caution")
                reasons.append("Contains output redirection")
                if two == ">>":
                    buf.append(two)
                    main_skip_until = i + 2
                    continue
            if ch == "&" and not (i > 0 and command[i - 1] == ">"):
                flush(False)
                continue

        buf.append(ch)

    flush(False)
    unclosed = main_lex.in_single or main_lex.in_double
    if fork_bomb:
        return _ScanResult(
            segments=[],
            reasons=["Fork bomb pattern detected"],
            min_level="blocked",
            unclosed=False,
            redirect_targets=redirect_targets,
            substitution_inners=substitution_inners,
        )
    return _ScanResult(
        segments=segments,
        reasons=reasons,
        min_level=min_level,
        unclosed=unclosed,
        redirect_targets=redirect_targets,
        substitution_inners=substitution_inners,
    )


def _base_command_name(token: str) -> str:
    name = os.path.basename(token).lower()
    if name.endswith(".exe"):
        name = name[:-4]
    return name


def _strip_sudo(tokens: list[str]) -> tuple[list[str], bool]:
    """Strip leading sudo and its options so underlying destructive commands are still caught."""
    if not tokens or _base_command_name(tokens[0]) != "sudo":
        return tokens, False

    idx = 1
    while idx < len(tokens) and tokens[idx].startswith("-"):
        flag = tokens[idx]
        idx += 1
        if flag in ("-u", "-g", "-h", "-p", "-C", "-T") and idx < len(tokens):
            idx += 1
    return tokens[idx:], True


def _segment_words(raw: str, posix_mode: bool) -> tuple[list[str], bool, bool]:
    """Keep conditional grammar separate from executable words; parse each segment once."""
    prefix = _CONDITIONAL_PREFIX.match(raw) if posix_mode else None
    conditional = prefix is not None or (posix_mode and raw == "fi")
    if prefix:
        raw = raw[prefix.end() :]
    if conditional and raw == "fi":
        raw = ""
    try:
        return shlex.split(raw, posix=posix_mode), conditional, False
    except ValueError:
        return raw.split(), conditional, True


def touches_sensitive_data(command: str, ctx: Context) -> bool:
    """Use the same sensitive-data decision as execution, including nested substitutions."""
    return classify(command, ctx).touches_sensitive_data


def _sensitive_docker_inspection(tokens: list[str]) -> bool:
    """Keep raw inspection JSON local; recognize only explicitly bounded field selection."""
    if not tokens or _base_command_name(tokens[0]) != "docker" or "inspect" not in tokens[1:]:
        return False
    args = tokens[tokens.index("inspect", 1) + 1 :]
    if len(args) >= 2 and args[0] in {"-f", "--format"}:
        template, targets = args[1], args[2:]
    elif args and args[0].startswith("--format="):
        template, targets = args[0][len("--format=") :], args[1:]
    else:
        return True
    return not (
        template.strip("\"'") in DOCKER_INSPECT_PUBLIC_FORMATS
        and targets
        and all(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.:/-]*", name) for name in targets)
    )


def _touches_sensitive_data(command: str, words: list[tuple[list[str], bool, bool]]) -> bool:
    """Check sensitive markers in the original text and the already parsed segments."""
    lowered_raw = command.lower()
    if any(marker in lowered_raw for marker in SENSITIVE_PATH_MARKERS):
        return True
    for tokens, _, _ in words:
        if not tokens:
            continue
        unwrapped, _had_sudo = _strip_sudo(tokens)
        if unwrapped and _base_command_name(unwrapped[0]) in SENSITIVE_ENV_COMMANDS:
            return True
        if _sensitive_docker_inspection(unwrapped):
            return True
        lowered_tokens = " ".join(t.lower().strip("\"'") for t in tokens)
        if any(marker in lowered_tokens for marker in SENSITIVE_PATH_MARKERS):
            return True
    return False


def _normalize_rm_target(target: str) -> str:
    cleaned = target.strip().strip("\"'")
    lower = re.sub(r"/+", "/", cleaned.lower())
    while lower.endswith("/.") or lower.endswith("/.."):
        lower = lower[:-2] if lower.endswith("/.") else lower[:-3]
        lower = re.sub(r"/+", "/", lower)
    return lower.rstrip("/") or "/"


def _normalize_write_target(path: str) -> str:
    """Lowercase and collapse slash variants for write-target comparisons."""
    return re.sub(r"/+", "/", path.strip().strip("\"'").replace("\\", "/").lower())


def _is_system_write_target(path: str) -> bool:
    """Return True for write destinations that overwriting would damage the system."""
    norm = path.strip().strip("\"'").lower()
    if not norm:
        return False
    if WINDOWS_DRIVE_ROOT_RE.match(norm):
        return True
    collapsed = _normalize_write_target(path)
    if collapsed in BLOCKED_RM_TARGETS:
        return True
    if any(collapsed.startswith(prefix) for prefix in SYSTEM_WRITE_PREFIXES):
        return True
    return any(norm.startswith(marker) for marker in WINDOWS_SYSTEM_WRITE_MARKERS)


def _classify_token_sequence(tokens: list[str], ctx: Context) -> Verdict:
    """Classify a command given as tokens (find -exec / xargs inner commands)."""
    unwrapped, _had_sudo = _strip_sudo(tokens)
    if not unwrapped:
        return Verdict(level="caution", reasons=["Empty inner command"])
    base = _base_command_name(unwrapped[0])
    if base in SHELL_INTERPRETERS and "-c" in unwrapped:
        idx = unwrapped.index("-c")
        if idx + 1 < len(unwrapped):
            return classify(unwrapped[idx + 1], ctx)
        return Verdict(level="caution", reasons=["Inline shell code via -c"])
    return classify(" ".join(tokens), ctx)


def _classify_encoded_powershell(value: str, ctx: Context) -> Verdict:
    """Decode a PowerShell -EncodedCommand (UTF-16LE base64) and classify the script."""
    try:
        script = base64.b64decode(value, validate=True).decode("utf-16le")
    except (ValueError, UnicodeDecodeError):
        return Verdict(level="caution", reasons=["Encoded PowerShell command could not be decoded"])
    inner = classify(script, ctx)
    if inner.level == "blocked":
        return Verdict(
            level="blocked",
            reasons=["Blocked encoded PowerShell command", *inner.reasons],
        )
    return Verdict(level="caution", reasons=["Runs encoded PowerShell command"])


def _is_blocked_rm_target(target: str) -> bool:
    norm = _normalize_rm_target(target)
    if norm in BLOCKED_RM_TARGETS:
        return True
    return any(norm.startswith(prefix) for prefix in BLOCKED_SYSTEM_PREFIXES)


def _classify_rm(tokens: list[str]) -> Verdict:
    has_recursive = False
    has_force = False
    targets: list[str] = []
    parsing_flags = True

    for tok in tokens[1:]:
        if parsing_flags and tok == "--":
            parsing_flags = False
            continue
        if parsing_flags and tok.startswith("--"):
            if tok == "--recursive":
                has_recursive = True
            elif tok == "--force":
                has_force = True
            continue
        if parsing_flags and tok.startswith("-") and len(tok) > 1:
            chars = tok[1:].lower()
            if "r" in chars:
                has_recursive = True
            if "f" in chars:
                has_force = True
            continue
        targets.append(tok)

    if (has_recursive or has_force) and any(_is_blocked_rm_target(t) for t in targets):
        return Verdict(
            level="blocked",
            reasons=["Blocked destructive rm targeting root, home, wildcard, or system directory"],
        )
    return Verdict(level="caution", reasons=["Uses rm (deletes files)"])


def _classify_chmod_chown(cmd: str, tokens: list[str]) -> Verdict:
    recursive = any(
        tok == "--recursive" or (tok.startswith("-") and not tok.startswith("--") and "R" in tok)
        for tok in tokens[1:]
    )
    operands = [t for t in tokens[1:] if not t.startswith("-")]
    if recursive and any(
        t.rstrip("/") in ("", "/") or t in BLOCKED_CHMOD_CHOWN_TARGETS for t in operands
    ):
        return Verdict(
            level="blocked",
            reasons=[f"Blocked recursive {cmd} targeting root directory"],
        )
    return Verdict(level="caution", reasons=[f"Modifies file permissions/ownership via {cmd}"])


def _classify_windows_delete(cmd: str, tokens: list[str]) -> Verdict:
    lower_tokens = [t.lower() for t in tokens[1:]]
    if cmd in ("remove-item", "ri", "rm"):
        has_recurse = any(
            t == "-recurse" or t.startswith("-recurse") or t == "-r" for t in lower_tokens
        )
        has_force = any(t == "-force" or t.startswith("-force") or t == "-fo" for t in lower_tokens)
        has_drive_root = any(
            WINDOWS_DRIVE_ROOT_RE.match(t) for t in lower_tokens if not t.startswith("-")
        )
        if has_recurse and has_force and has_drive_root:
            return Verdict(
                level="blocked",
                reasons=["Blocked recursive forced Remove-Item on a drive root"],
            )
        return Verdict(level="caution", reasons=[f"Uses {cmd} (deletes files)"])

    if cmd in ("del", "erase", "rd", "rmdir"):
        has_s = "/s" in lower_tokens
        has_q = "/q" in lower_tokens
        has_drive_root = any(
            WINDOWS_DRIVE_ROOT_RE.match(t) for t in lower_tokens if not t.startswith("/")
        )
        if has_s and has_q and has_drive_root:
            return Verdict(
                level="blocked", reasons=["Blocked silent recursive del on a drive root"]
            )
        return Verdict(level="caution", reasons=[f"Uses {cmd} (deletes files)"])

    return Verdict(level="caution", reasons=[f"Unknown Windows command '{cmd}'"])


def _classify_git(tokens: list[str]) -> Verdict:
    args = [t for t in tokens[1:] if t]
    if not args:
        return Verdict(level="caution", reasons=["Bare git command without read-only subcommand"])

    sub = args[0].lower()
    if sub == "clean":
        return Verdict(level="caution", reasons=["git clean permanently removes untracked files"])

    if sub == "branch":
        options = args[1:]
        listing = "-l" in options or "--list" in options
        if all(
            arg in GIT_BRANCH_LISTING_FLAGS or (listing and not arg.startswith("-"))
            for arg in options
        ):
            return Verdict(level="safe", reasons=["Read-only git branch listing"])
        return Verdict(level="caution", reasons=["May create or modify a git branch"])

    if sub == "remote":
        if args[1:] in (["-v"], ["--verbose"]):
            return Verdict(level="safe", reasons=["Read-only git remote -v"])
        return Verdict(level="caution", reasons=["Non-read-only git remote operation"])

    if (sub,) in SAFE_SUBCOMMANDS["git"]:
        return Verdict(level="safe", reasons=[f"Read-only git {sub}"])

    return Verdict(level="caution", reasons=[f"Mutating or non-allowlisted git {sub}"])


def _classify_docker(tokens: list[str]) -> Verdict:
    args = [t.lower() for t in tokens[1:] if not t.startswith("-")]
    if not args:
        return Verdict(level="caution", reasons=["Bare docker command"])
    if args[:2] == ["system", "prune"]:
        return Verdict(
            level="caution",
            reasons=["docker system prune deletes stopped containers, images, and volumes"],
        )
    if len(args) >= 2 and (args[0], args[1]) in SAFE_SUBCOMMANDS["docker"]:
        return Verdict(level="safe", reasons=[f"Read-only docker {args[0]} {args[1]}"])
    if (args[0],) in SAFE_SUBCOMMANDS["docker"]:
        return Verdict(level="safe", reasons=[f"Read-only docker {args[0]}"])
    return Verdict(
        level="caution", reasons=[f"Mutating or non-allowlisted docker {' '.join(args[:2])}"]
    )


def _classify_ip(tokens: list[str]) -> Verdict:
    args = [t.lower() for t in tokens[1:] if not t.startswith("-")]
    if args and (args[0],) in SAFE_SUBCOMMANDS["ip"]:
        if any(act in IP_MUTATING_ACTIONS for act in args[1:]):
            return Verdict(level="caution", reasons=["Mutating ip addr operation"])
        return Verdict(level="safe", reasons=["Read-only ip addr inspection"])
    return Verdict(level="caution", reasons=["Non-allowlisted ip command"])


def _classify_find(tokens: list[str], ctx: Context) -> Verdict:
    caution: str | None = None
    for idx, tok in enumerate(tokens[1:], start=1):
        if tok.lower() in FIND_DANGEROUS_FLAGS:
            if tok.lower() in ("-exec", "-execdir", "-ok", "-okdir"):
                inner_tokens: list[str] = []
                for inner_tok in tokens[idx + 1 :]:
                    if inner_tok in (";", "\\;", "+"):
                        break
                    inner_tokens.append(inner_tok)
                if inner_tokens:
                    inner = _classify_token_sequence(inner_tokens, ctx)
                    if inner.level == "blocked":
                        return Verdict(
                            level="blocked",
                            reasons=["Blocked command executed via find", *inner.reasons],
                        )
            caution = caution or f"find uses {tok}"
    if caution:
        return Verdict(level="caution", reasons=[caution])
    return Verdict(level="safe", reasons=["Read-only find query"])


def _apply_sudo_prefix(verdict: Verdict, reasons: list[str], min_level: RiskLevel) -> Verdict:
    """Combine a sub-classifier result with any leading sudo reason and level."""
    return Verdict(level=_worst_level(min_level, verdict.level), reasons=reasons + verdict.reasons)


def _classify_destructive_segment(
    cmd: str,
    unwrapped: list[str],
    ctx: Context,
    reasons: list[str],
    min_level: RiskLevel,
) -> Verdict | None:
    """Classify destructive filesystem and device commands; None falls through."""
    if cmd in BLOCKED_COMMANDS or cmd.startswith(BLOCKED_COMMAND_PREFIXES):
        return Verdict(level="blocked", reasons=[f"Blocked dangerous command '{cmd}'"])

    # PowerShell/cmd aliases for Remove-Item / rmdir must not fall through to
    # the POSIX rm rules (or to "unknown command").
    if ctx.shell.lower() in ("powershell", "cmd") and cmd in ("ri", "rm", "rd", "rmdir"):
        canonical = "remove-item" if cmd in ("ri", "rm") else cmd
        return _apply_sudo_prefix(
            _classify_windows_delete(canonical, unwrapped), reasons, min_level
        )

    if cmd == "rm":
        return _apply_sudo_prefix(_classify_rm(unwrapped), reasons, min_level)

    if cmd == "dd":
        if any(t.lower().startswith("of=/dev/") or t.lower() == "of=/dev" for t in unwrapped[1:]):
            return Verdict(level="blocked", reasons=["Blocked dd writing directly to /dev device"])
        return Verdict(level="caution", reasons=[*reasons, "Uses dd"])

    if cmd in ("chmod", "chown"):
        return _apply_sudo_prefix(_classify_chmod_chown(cmd, unwrapped), reasons, min_level)

    if cmd in ("remove-item", "del", "erase", "rd", "rmdir"):
        return _apply_sudo_prefix(_classify_windows_delete(cmd, unwrapped), reasons, min_level)

    if cmd in ("cp", "mv"):
        operands = [t for t in unwrapped[1:] if not t.startswith("-")]
        if operands and _is_system_write_target(operands[-1]):
            return Verdict(
                level="blocked",
                reasons=[f"Blocked {cmd} writing to system path '{operands[-1]}'"],
            )
        # Non-system destinations fall through to the CAUTION_COMMANDS rule.

    if cmd == "tee":
        operands = [t for t in unwrapped[1:] if not t.startswith("-")]
        if any(_is_system_write_target(t) for t in operands):
            return Verdict(level="blocked", reasons=["Blocked tee writing to a system path"])
        return Verdict(level="caution", reasons=[*reasons, "Writes output via tee"])

    return None


def _classify_powershell_segment(
    cmd: str, unwrapped: list[str], ctx: Context, reasons: list[str]
) -> Verdict | None:
    """Classify inline PowerShell commands, returning None when no inline flag is used."""
    lower_args = [t.lower() for t in unwrapped[1:]]
    inline_idx = next((i for i, t in enumerate(lower_args) if t in POWERSHELL_INLINE_FLAGS), None)
    if inline_idx is None:
        return None
    flag = lower_args[inline_idx]
    script_idx = inline_idx + 2  # +1 for the command name, +1 past the flag
    script = unwrapped[script_idx] if script_idx < len(unwrapped) else ""
    if flag == "-encodedcommand" and script.strip():
        encoded = _classify_encoded_powershell(script.strip("\"'"), ctx)
        return Verdict(level=encoded.level, reasons=[*reasons, *encoded.reasons])
    if script.strip():
        inner = classify(script.strip().strip("\"'"), ctx)
        if inner.level == "blocked":
            return Verdict(
                level="blocked",
                reasons=["Blocked inline PowerShell script", *inner.reasons],
            )
    return Verdict(level="caution", reasons=[*reasons, f"Executes inline {cmd} code"])


def _classify_inline_segment(
    cmd: str, unwrapped: list[str], ctx: Context, reasons: list[str]
) -> Verdict | None:
    """Classify eval, shell, PowerShell, xargs, and inline-code invocations."""
    if cmd == "eval":
        script = " ".join(unwrapped[1:])
        if script.strip():
            inner = classify(script, ctx)
            if inner.level == "blocked":
                return Verdict(
                    level="blocked",
                    reasons=["Blocked command executed via eval", *inner.reasons],
                )
        return Verdict(level="caution", reasons=[*reasons, "Executes evaluated string via eval"])

    if cmd in SHELL_INTERPRETERS and "-c" in unwrapped[1:]:
        idx = unwrapped.index("-c")
        script = unwrapped[idx + 1] if idx + 1 < len(unwrapped) else ""
        if script.strip():
            inner = classify(script, ctx)
            if inner.level == "blocked":
                return Verdict(
                    level="blocked",
                    reasons=[f"Blocked inline script via {cmd} -c", *inner.reasons],
                )
        return Verdict(level="caution", reasons=[*reasons, f"Executes inline script via {cmd} -c"])

    if cmd in ("powershell", "pwsh"):
        verdict = _classify_powershell_segment(cmd, unwrapped, ctx, reasons)
        if verdict is not None:
            return verdict

    if cmd == "xargs":
        target_idx = next(
            (
                i
                for i, t in enumerate(unwrapped)
                if i > 0 and _base_command_name(t) in XARGS_COMMANDS
            ),
            None,
        )
        if target_idx is not None:
            inner = _classify_token_sequence(unwrapped[target_idx:], ctx)
            if inner.level == "blocked":
                return Verdict(
                    level="blocked",
                    reasons=["Blocked command executed via xargs", *inner.reasons],
                )
        return Verdict(level="caution", reasons=[*reasons, "Executes command via xargs"])

    inline_flags = INTERPRETER_INLINE_FLAGS.get(cmd)
    if inline_flags:
        used_flag = next((t for t in unwrapped[1:] if t in inline_flags), None)
        if used_flag is not None:
            return Verdict(
                level="caution",
                reasons=[*reasons, f"Runs inline code via {cmd} {used_flag}"],
            )

    return None


def _classify_allowlisted_segment(
    cmd: str,
    unwrapped: list[str],
    ctx: Context,
    reasons: list[str],
    min_level: RiskLevel,
) -> Verdict:
    """Classify allowlisted, version, and family-specific commands down to the fallback."""
    if cmd in CAUTION_COMMANDS:
        return Verdict(
            level="caution", reasons=[*reasons, f"Command '{cmd}' requires confirmation"]
        )

    if cmd in VERSION_SAFE_TOOLS and len(unwrapped) == 2 and unwrapped[1] in VERSION_FLAGS:
        return Verdict(
            level=_worst_level(min_level, "safe"),
            reasons=[*reasons, f"Version check for {cmd}"],
        )

    if cmd in {"python", "python3"} and unwrapped[1:] == ["-m", "pip", "list"]:
        return Verdict(
            level="caution",
            reasons=[*reasons, "Lists packages through Python; local modules can affect execution"],
        )

    if cmd == "find":
        return _apply_sudo_prefix(_classify_find(unwrapped, ctx), reasons, min_level)

    if cmd == "git":
        return _apply_sudo_prefix(_classify_git(unwrapped), reasons, min_level)

    if cmd == "docker":
        return _apply_sudo_prefix(_classify_docker(unwrapped), reasons, min_level)

    if cmd == "ip":
        return _apply_sudo_prefix(_classify_ip(unwrapped), reasons, min_level)

    if cmd in SAFE_SUBCOMMANDS:
        args_tuple = tuple(unwrapped[1:])
        for allowed in SAFE_SUBCOMMANDS[cmd]:
            if args_tuple[: len(allowed)] == allowed:
                return Verdict(
                    level=_worst_level(min_level, "safe"),
                    reasons=[*reasons, f"Read-only {cmd} {' '.join(allowed)}"],
                )

    if (
        cmd in PACKAGE_MUTATING_SUBCOMMANDS
        and unwrapped[1:]
        and unwrapped[1].lower() in PACKAGE_MUTATING_SUBCOMMANDS[cmd]
    ):
        return Verdict(level="caution", reasons=[*reasons, f"Package modification via {cmd}"])

    if cmd in SAFE_COMMANDS or cmd in SAFE_WINDOWS_COMMANDS:
        return Verdict(
            level=_worst_level(min_level, "safe"),
            reasons=[*reasons, f"Read-only command '{cmd}'"],
        )

    return Verdict(
        level="caution", reasons=[*reasons, f"Command '{cmd}' is not on the safe allowlist"]
    )


def _uniq_output_target(args: list[str]) -> tuple[str | None, bool]:
    """Read the input/output operands without mistaking option values for filenames."""
    operands: list[str] = []
    index = 0
    options = True
    uncertain = False
    while index < len(args):
        arg = args[index]
        index += 1
        if options and arg == "--":
            options = False
        elif options and arg.startswith("--"):
            flag, separator, _ = arg.partition("=")
            if flag in UNIQ_LONG_VALUE_OPTIONS:
                if not separator:
                    index += 1
            elif flag not in UNIQ_FLAG_OPTIONS:
                uncertain = True
        elif options and arg.startswith("-") and arg != "-":
            for position, flag in enumerate(arg[1:], 1):
                if f"-{flag}" in UNIQ_VALUE_OPTIONS:
                    if position == len(arg) - 1:
                        index += 1
                    break
                if flag not in UNIQ_SHORT_FLAGS:
                    uncertain = True
        else:
            operands.append(arg)
    return (operands[1] if len(operands) >= 2 else None), uncertain


def _output_target_verdict(cmd: str, target: str) -> Verdict | None:
    """Apply the same protected-destination rule as ordinary redirections."""
    if _normalize_write_target(target) not in SAFE_WRITE_SINKS and _is_system_write_target(target):
        return Verdict(level="blocked", reasons=[f"Blocked {cmd} writing to a system path"])
    return None


def _output_option_verdict(cmd: str, args: list[str]) -> Verdict | None:
    """Account for explicit output files just as we do for shell redirection."""
    if cmd == "uniq":
        target, uncertain = _uniq_output_target(args)
        if target is not None:
            return _output_target_verdict(cmd, target) or Verdict(
                level="caution", reasons=["uniq may write an output file"]
            )
        if uncertain:
            return Verdict(level="caution", reasons=["Unrecognized uniq options"])
        return None

    options = OUTPUT_FILE_OPTIONS.get(cmd)
    if not options:
        return None
    writes = False
    for index, arg in enumerate(args):
        if arg == "--":
            break
        flag, separator, value = arg.partition("=")
        if flag in options:
            target = value if separator else (args[index + 1] if index + 1 < len(args) else "")
        elif cmd == "sort" and (match := SORT_SHORT_OUTPUT_OPTION.fullmatch(arg)):
            target = match[1] or (args[index + 1] if index + 1 < len(args) else "")
        else:
            continue
        writes = True
        if (blocked := _output_target_verdict(cmd, target)) is not None:
            return blocked
    return Verdict(level="caution", reasons=[f"{cmd} may write an output file"]) if writes else None


def _classify_segment(tokens: list[str], ctx: Context) -> Verdict:
    if not tokens:
        return Verdict(level="caution", reasons=["Empty command segment"])

    unwrapped, had_sudo = _strip_sudo(tokens)
    reasons: list[str] = ["Uses sudo (elevated privileges)"] if had_sudo else []
    min_level: RiskLevel = "caution" if had_sudo else "safe"

    if not unwrapped:
        return Verdict(level="caution", reasons=reasons or ["Incomplete sudo command"])

    cmd = _base_command_name(unwrapped[0])
    verdict = _classify_destructive_segment(cmd, unwrapped, ctx, reasons, min_level)
    if verdict is None:
        verdict = _classify_inline_segment(cmd, unwrapped, ctx, reasons)
    if verdict is None:
        verdict = _classify_allowlisted_segment(cmd, unwrapped, ctx, reasons, min_level)
    if verdict.level != "blocked":
        output = _output_option_verdict(cmd, unwrapped[1:])
        if output and _LEVEL_RANK[output.level] >= _LEVEL_RANK[verdict.level]:
            return _apply_sudo_prefix(output, reasons, min_level)
        if (
            verdict.level == "safe"
            and ctx.shell.lower() not in ("powershell", "cmd")
            and unwrapped[0] != cmd
            and unwrapped[0] not in {f"/bin/{cmd}", f"/usr/bin/{cmd}"}
        ):
            return Verdict(level="caution", reasons=["Executable is not a standard command name"])
    return verdict


def classify(command: str, ctx: Context) -> Verdict:
    """Classify a proposed command into 'safe', 'caution', or 'blocked'.

    This function is pure and deterministic: no network, no subprocesses, no I/O.
    """
    stripped = command.strip()
    if not stripped:
        return Verdict(level="caution", reasons=["Empty command"])

    scan = _scan_command(stripped)
    segments = scan.segments
    posix_mode = ctx.shell.lower() not in ("powershell", "cmd")
    words = [_segment_words(seg.raw, posix_mode) for seg in segments]
    sensitive = _touches_sensitive_data(stripped, words)
    scan_reasons = scan.reasons
    overall_level = scan.min_level
    if overall_level == "blocked":
        return Verdict(level="blocked", reasons=scan_reasons, touches_sensitive_data=sensitive)

    if scan.unclosed:
        return Verdict(
            level="caution",
            reasons=["Could not parse shell command cleanly (unclosed quote)"],
            touches_sensitive_data=sensitive,
        )

    if not segments:
        return Verdict(
            level="caution",
            reasons=scan_reasons or ["Empty command"],
            touches_sensitive_data=sensitive,
        )

    # Command substitution executes its contents: a blocked inner command
    # blocks the whole command (the scanner already forces at least caution).
    for inner in scan.substitution_inners:
        if inner.strip():
            inner_verdict = classify(inner, ctx)
            sensitive = sensitive or inner_verdict.touches_sensitive_data
            if inner_verdict.level == "blocked":
                return Verdict(
                    level="blocked",
                    reasons=[
                        "Blocked command inside command substitution",
                        *inner_verdict.reasons,
                    ],
                    touches_sensitive_data=sensitive,
                )

    # Redirection into a system path overwrites system files; /dev/null is a harmless sink.
    for target in scan.redirect_targets:
        if _normalize_write_target(target) not in SAFE_WRITE_SINKS and _is_system_write_target(
            target
        ):
            return Verdict(
                level="blocked",
                reasons=[f"Blocked redirection to system path '{target}'"],
                touches_sensitive_data=sensitive,
            )

    all_reasons: list[str] = list(scan_reasons)
    pipeline_downloader = False
    pipeline_decoder = False

    conditional = any(is_conditional for _, is_conditional, _ in words)
    if conditional:
        overall_level = _worst_level(overall_level, "caution")
        all_reasons.append("Uses a shell conditional; review the branches")
    for seg, (tokens, is_conditional, parse_failed) in zip(segments, words, strict=True):
        if not seg.via_pipe_from_prev:
            pipeline_downloader = False
            pipeline_decoder = False
        if parse_failed:
            overall_level = _worst_level(overall_level, "caution")
            all_reasons.append("Could not parse segment with shlex")
            continue

        if is_conditional and not tokens:
            continue
        unwrapped, _ = _strip_sudo(tokens)
        base_cmd = _base_command_name(unwrapped[0]) if unwrapped else ""

        if (
            seg.via_pipe_from_prev
            and (pipeline_downloader or pipeline_decoder)
            and base_cmd in BLOCKED_PIPE_INTERPRETERS
        ):
            source = "downloaded" if pipeline_downloader else "decoded"
            return Verdict(
                level="blocked",
                reasons=[f"Blocked {source} script pipe into {base_cmd}"],
                touches_sensitive_data=sensitive,
            )

        if base_cmd in BLOCKED_PIPE_DOWNLOADERS:
            pipeline_downloader = True
        if base_cmd in DECODE_COMMANDS:
            pipeline_decoder = True

        seg_verdict = _classify_segment(tokens, ctx)
        overall_level = _worst_level(overall_level, seg_verdict.level)
        # The conditional itself already requires review. Do not describe syntax
        # tokens as unknown programs or list harmless operations in every branch.
        simple_test = tokens and tokens[0] in {"[", "[[", "test"}
        if not conditional or (seg_verdict.level != "safe" and not simple_test):
            all_reasons.extend(seg_verdict.reasons)

    if sensitive:
        overall_level = _worst_level(overall_level, "caution")
        all_reasons.append("Touches sensitive path or may expose secrets")

    deduped_reasons = list(dict.fromkeys(all_reasons))
    return Verdict(
        level=overall_level,
        reasons=deduped_reasons or ["Classified"],
        touches_sensitive_data=sensitive,
    )
