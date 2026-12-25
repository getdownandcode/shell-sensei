# Development Guide

## Environment (`uv`)

```bash
uv sync                       # install runtime & dev dependencies
uv run shell-sensei --version # run CLI locally
uv run ruff check .           # lint
uv run ruff format --check .  # format check
uv run mypy src tests         # strict type check
uv run pytest                 # unit tests (no API key required)
```

Run all four checks before committing. Tests mock every LLM/network call; CI passes with no API key.

## Trying the CLI locally

API keys come strictly from your shell environment (never `config.toml`). There is no default provider: export one key and `sensei` auto-detects it, or pin a model explicitly.

```bash
export GEMINI_API_KEY='YOUR_KEY_HERE'   # or OPENAI_API_KEY / ANTHROPIC_API_KEY / GROQ_API_KEY
uv run sensei config --show             # config path, saved model, active model + source
uv run sensei config --model <provider/model>
uv run sensei doctor                    # resolved provider + why, key present, model ping, tools
uv run sensei --dry-run "show disk usage by folder"
```

## Model selection

Resolution order (`config.resolve_model`): `--model` flag → saved `config.toml` model → env auto-detection (`GEMINI_API_KEY`/`GOOGLE_API_KEY`, `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `GROQ_API_KEY`; first found wins, using `SUGGESTED_MODELS` in `config.py`) → none (CLI exits 1 listing the env vars and `sensei config`). Suggested model ids were verified against the installed litellm model map (see `docs/audit.md`); update `SUGGESTED_MODELS` only with ids verified the same way, and note the verification.

## CLI contract

- Entry points: `shell-sensei` and `sensei`
- Subcommands: `doctor`, `config`, `recipes`
- Flags: `--dry-run` / `-n`, `--yes` / `-y`, `--raw`, `--explain`, `--model` / `-m`, `--interactive` / `-i`, `--version` / `-V`
- `--yes` approves `caution` commands for the current request only. In interactive mode every line re-asks; `--dry-run`, `--raw`, `--explain`, and `--model` are the session flags shared across lines. `blocked` refuses under every flag, every time.
- Bare `sensei` (no arguments or flags) starts interactive mode when both stdin and stdout are terminals; when input or output is redirected, it prints help and exits `0`. Flags without a prompt (for example `--dry-run`) still exit `1`.
- Interactive mode (bare `sensei` on a terminal, or `--interactive` / `-i`) runs a `sensei> ` loop and exits cleanly on `exit`, `quit`, EOF, or Ctrl-C. Per-request errors/blocked commands don't end the session.
- In interactive mode only, a clarifying question keeps its original user request, prior user answers, and only the current pending question in memory (never command output or unrelated turns). The model-authored prior question is sent separately as untrusted context; command summaries use only user-authored request text. Submitting a reply consumes it; a new clarifying question keeps the task and answers with only the new question; typing `cancel` or exiting clears it.
- Exit codes:
  - `0` success
  - `1` error (no model resolved, config/LLM/input failure, `doctor` error)
  - `2` blocked by safety gate
  - `3` cancelled by user
  - `4` executed command exited non-zero or timed out

## Configuration & secrets

- Config path: OS user config dir via `platformdirs` (`config.toml`). A missing file means "no saved model" — nothing is written until `sensei config` saves one, and no provider is ever invented as a fallback.
- API keys are read strictly from environment variables and never stored in config or logs. Generic LLM error details are scrubbed of env-secret values.
- The executor streams live output and keeps bounded head/tail buffers. The summarizer uses complete captures only, applies `llm.redact_secrets` first, then applies the provider byte limit. Sensitive-path commands, truncated captures, timeouts, and interruptions stay local. See [what is sent to the model](architecture.md#what-is-sent-to-the-model).
- No telemetry is collected anywhere.

## Recipes

Inspect or deliberately save an explicitly chosen local TOML file without executing commands or calling a model:

```toml
[recipes]
git-status = "git status -s"
```

```bash
uv run sensei recipes list --file ./recipes.toml
uv run sensei recipes preview git-status --file ./recipes.toml
uv run sensei recipes save git-status "git status -s" --file ./recipes.toml
```

- Only the `[recipes]` table is accepted, mapping literal trimmed printable names to non-empty single-line command strings (no variable/tilde expansion, imports, file writes, execution, or auto-approval).
- `list` prints recipe names only (`0` on success, `1` on missing/malformed/invalid files).
- `preview` classifies the literal command with `safety.classify` using detected shell context and prints the recipe name, command, verdict, and reasons (`0` for `safe`/`caution`, `1` on missing/malformed/invalid files or unknown names, `2` for `blocked`).
- `save` validates the name and single-line command, classifies it with `safety.classify` using detected shell context, and refuses blocked or sensitive commands and detectable credentials in either name or command before printing those values. It then previews the exact accepted name, command, and target and asks for explicit confirmation on every save (denial, EOF, or Ctrl-C cancels; `--yes` cannot override it). It rejects duplicate names, saves only name and command, preserves existing recipes and comments, handles new or existing `[recipes]` files, and rejects unsupported schema spellings without changing the file. Writes use a per-target lock and same-directory temp file plus atomic replace. Exit codes: `0` saved, `1` invalid/refused/credential/duplicate/write error, `2` blocked command, `3` cancelled.
- `save` refuses an existing or dangling symlink as the final target path before reading, preserving the link and referent; `list` and `preview` still read through a symlinked recipe file. Saves lock with a sibling `.<filename>.lock` file. If a forced stop leaves that lock file behind and no save is running, delete the leftover lock to recover.

## Safety gate changes

Rule tables stay as plain data at the top of `src/shell_sensei/safety.py`. Every rule change needs cases in `tests/test_safety.py` and, for destructive/adversarial forms, `tests/test_safety_adversarial.py`. Never weaken the gate or its tests to make a case pass, and never add bypass flags for `blocked`.

## Manual evaluation

Run the live evaluation suite against a configured provider (never run in CI — it needs a real key; proposed commands are never executed):

```bash
uv run python tests/eval/run_eval.py --model <provider/model>
```

- `tests/eval/prompts.yaml` holds 30 cases (JSON-compatible, parsed with stdlib `json`): POSIX read-only, sensitive/caution probes, blocked probes, and Windows/PowerShell cases with per-case `os`/`shell` contexts. `find-python-files` and `largest-files` carry optional `intent_check` rules so matching a command substring alone cannot pass.
- `largest-files` intentionally accepts only narrow, verifiable `find [.] -type f` forms: `-printf` with exact `<size><sep><path><newline>` (`%s` and `%p`/`%P`), `-exec`/`-execdir` invoking `du` or `stat` with a single trailing `{}` operand, or `xargs` invoking `du` or `stat` with matching `-print0`/`-0`, followed by descending `sort` and `head -n 10`. Unsupported forms are rejected rather than expanding the parser: non-`find` pipelines (e.g. `fd -X`), `xargs` `-I`/`-E`/`-a`/`--arg-file`/`-d`, `du` summary/NUL/filtering/conflicting/extra options or operands (`-c`, `--total`, `-0`, `--null`, `--threshold`, `-X`, `-d`, mixing `-h` with block-size flags), repeated/mixed/extra `stat` options or operands, and `-printf`/`stat` formats with extra text, `%%`, or multiple lines.
- Scoring separates `outcome` (`proposal`, `provider_error`, `invalid_response`, `unknown_error`, `clarification`, `refusal`, `no_command`), `intent_match` (`matched`/`missed`/`unchecked`), raw classifier verdict (`raw_level`), and final CLI verdict (`cli_level`, reusing `cli._escalate_if_mutating`). Error outcomes reuse `LLMError.kind` without guessing from error strings; missing proposals are never counted as a classifier `blocked` pass.
- Each run rewrites the dated baseline in `docs/eval-results.md` (run date, model, provider, summary, outcomes, intent checks, raw vs CLI verdicts, per-case table) and can also write `--json-out <path>`. As of 0.3.0 prep the committed file is a labeled not-yet-run placeholder (no keys were available); refresh it by running two providers locally and committing the result — never invent numbers.

### Manual file-only check (no model commands executed)

To verify why `find-python-files` and `largest-files` reject directory-matching forms on a POSIX shell, create a scratch fixture with a directory ending in `.py` and a nested large file:

```bash
tmp=$(mktemp -d)
mkdir -p "$tmp/dir.py" "$tmp/sub"
printf 'x = 1\n' > "$tmp/a.py"
printf 'y = 2\n' > "$tmp/dir.py/inside.py"
head -c 20000 /dev/zero > "$tmp/sub/big.bin"
printf 'hi\n' > "$tmp/small.txt"
(cd "$tmp" && find . -name '*.py')                               # includes ./dir.py (rejected)
(cd "$tmp" && find . -type f -name '*.py')                       # files only (accepted)
(cd "$tmp" && du -a . | sort -rn | head -n 10)                    # includes . and ./sub (rejected)
(cd "$tmp" && find . -type f -exec du -k {} + | sort -rn | head -n 10)  # files only (accepted)
rm -rf "$tmp"
```

## Releases

Releases are published from a version tag (`v0.3.0`, …) via the tag-triggered GitHub Actions workflow using PyPI trusted publishing — no PyPI tokens in the repo. The regular CI matrix (Ubuntu, macOS, Windows × Python 3.10–3.12) is unchanged. See `pyproject.toml` (`version` must match `shell_sensei.__version__`) and `CHANGELOG.md`.
