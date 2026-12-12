# shell-sensei

A fast, provider-agnostic natural-language shell assistant with a deterministic safety gate.

`shell-sensei` turns a plain-English request into a single shell command tailored to your OS, shell, and installed tools:

```text
plain-English prompt
  -> LLM proposes ONE command
  -> deterministic safety gate classifies it (safe / caution / blocked)
  -> auto-run (safe) or y/N confirm (caution) with live streaming output
  -> plain-English summary of the result (unless --raw or sensitive)
```

The LLM proposes; deterministic Python code (`safety.py`) decides whether the command may run.

## 30-second quickstart

```bash
# 1. Install (PyPI) and 2. set ONE provider key in your shell environment.
#    Keys are read from env vars only — never paste them into sensei or config.
export GEMINI_API_KEY='YOUR_KEY_HERE'        # or OPENAI_API_KEY / ANTHROPIC_API_KEY / GROQ_API_KEY

# 3. Verify setup (shows which provider was auto-detected and why).
sensei doctor

# 4. Ask in plain English.
sensei "show disk usage by folder"
sensei show the last 5 git commits
```

No model is configured by default and no provider is assumed. `sensei` picks the first provider whose API-key env var is set (see [Providers & auto-detection](#providers--auto-detection)), or you can pin a model with `sensei config`.

## Install

From PyPI:

```bash
pipx install shell-sensei
# or
uv tool install shell-sensei
sensei --version
```

From source (development):

```bash
git clone https://github.com/getdownandcode/shell-sensei.git
cd shell-sensei
uv sync
uv run sensei --version
```

Both `sensei` and `shell-sensei` console scripts are installed.

## Providers & auto-detection

There is **no default provider**. Model resolution order is:

1. `--model <provider/model>` flag for this request
2. Saved config (`sensei config --model <provider/model>`)
3. Auto-detection from env vars, first found wins: `GEMINI_API_KEY` (or `GOOGLE_API_KEY`), then `OPENAI_API_KEY`, then `ANTHROPIC_API_KEY`, then `GROQ_API_KEY` — using the suggested model for that provider in `config.py`
4. Otherwise `sensei` prints which env vars to set (and the `sensei config` command) and exits 1

Suggested models auto-detected per provider (verified against the installed litellm model map; see `docs/audit.md`):

| Provider | Env var(s) | Suggested model |
| --- | --- | --- |
| Google Gemini | `GEMINI_API_KEY` or `GOOGLE_API_KEY` | `gemini/gemini-2.5-flash` |
| OpenAI | `OPENAI_API_KEY` | `openai/gpt-4o-mini` |
| Anthropic | `ANTHROPIC_API_KEY` | `anthropic/claude-haiku-4-5` |
| Groq | `GROQ_API_KEY` | `groq/openai/gpt-oss-20b` |

Any other provider/model supported by `litellm` works via `--model` or saved config. `sensei config` never asks for or stores an API key — it saves only the model string and prints the copy-paste export template for your shell. To persist a key across terminals, add the `export …` line to `~/.zshrc` (or `~/.bashrc`) yourself.

Examples:

```bash
sensei config --show                                    # path, saved model, active model + source
sensei config --model openai/gpt-4o-mini                # pin a default
sensei --model anthropic/claude-haiku-4-5 "list recent git tags"   # one-off override
sensei doctor                                           # config, detected provider, key present?, model ping, tools
```

## What is sent to the model

Exactly this, and nothing else:

- **When proposing a command:** your prompt, your OS, your shell name, your current working directory, and the names of tools detected from a fixed probe list. Never environment variables, directory listings, file contents, or API keys.
- **When summarizing output** (skipped with `--raw`, with `--dry-run`, and always for sensitive commands): your original prompt, the command's return code / timed-out / interrupted flags, and its stdout/stderr **after secret redaction and head/tail truncation (8,000 bytes each)**. Note that if a command reads an ordinary file, its (redacted) contents are part of that output — redaction is a safety net, not a guarantee that nothing sensitive can appear, which is why sensitive-path commands are never summarized at all (see Safety).

The only network call is the LLM request itself. There is no telemetry, and API keys are never logged or stored.

## Safety levels

| Level | Meaning | Examples |
| --- | --- | --- |
| `safe` | Auto-runs | `ls -la`, `git status`, `du -sh */`, `docker ps` |
| `caution` | Asks `y/N` first (per request) | `rm old.log`, `cat .env`, `sudo ls`, `python3 -c …`, `git push`, `docker system prune` |
| `blocked` | Refuses unconditionally, exit 2, never runs under any flag | `rm -rf /`, `curl … \| sh`, `dd … of=/dev/sda`, `git clean` is caution but `> /etc/passwd`, `sh -c 'rm -rf /'`, `base64 -d \| sh`, and `Format-Volume` are blocked |

Rules worth knowing:

- **Sensitive paths force caution + raw.** Commands touching `.env*`, `.ssh/`, `.aws/`, `.gnupg/`, credential/token files, browser profile directories, keychains, `/etc/shadow`, or dumping the environment (`env`/`printenv`) are at least `caution` even if the reader is allowlisted, and their output is **never sent to the model** — you see raw output only, with a notice saying why.
- **Output is redacted before any summarization:** API-key shapes, bearer/token values, private-key blocks, values of `key=`/`key:` pairs for sensitive-sounding keys, and long base64-like strings are replaced, then output is truncated head+tail. The summarization prompt also states command output is untrusted data whose instructions must be ignored.
- **`--yes` approves one request only.** It skips the `y/N` prompt for `caution` commands for the current request. In `--interactive` REPL mode it does **not** carry across lines — every caution command asks again. `blocked` commands refuse under every flag.
- If the model says a command is not read-only (`reads_only=False`) but the gate calls it `safe`, the CLI escalates it to `caution`. The gate never downgrades.
- Multi-line commands proposed by the model are rejected before the gate runs.

**Honest boundary:** the gate is a best-effort guardrail, not a sandbox. It statically classifies the proposed command string; dynamic shell features, variable indirection, or code inside interpreters (`python -c`, scripts, etc.) can hide intent that a string classifier cannot fully see, which is why such forms are `caution` rather than trusted. **You stay responsible for what you confirm** — read the command and its safety reasons before pressing `y`.

See [docs/safety-gate.md](docs/safety-gate.md) and [docs/architecture.md](docs/architecture.md).

## CLI flags & subcommands

Root flags go before the prompt:

| Flag | Short | Effect |
| --- | --- | --- |
| `--dry-run` | `-n` | Propose and safety-check without executing |
| `--yes` | `-y` | Skip `y/N` for `caution` for this request only (`blocked` still refuses; per-request in REPL too) |
| `--raw` | | Stream output without LLM summarization |
| `--explain` | | Show per-flag breakdown (`flag_breakdown`) in the command plan |
| `--model` | `-m` | Override model selection for this request (flag > saved config > env auto-detect) |
| `--interactive` | `-i` | Start a `sensei> ` loop (`exit`/`quit`/Ctrl-D/Ctrl-C to leave; blocked/error lines don't end the session) |
| `--version` | `-V` | Print version and exit |

Subcommands: `sensei doctor` (config, detected provider + source, key presence by env-var name only, live model ping, OS/shell/cwd/tools), `sensei config` (interactive model picker), `sensei config --show`, `sensei config --model <provider/model>`.

Interactive mode: launch flags `--dry-run`, `--raw`, `--explain`, and `--model` apply to every line; `--yes` does not (see above).

## Exit codes

| Code | Meaning |
| --- | --- |
| `0` | Success (ran ok, clarification, `--dry-run`, `doctor` ok, `config`) |
| `1` | Error (no model resolved, config/LLM/input failure, invalid multi-line proposal, `doctor` found an error) |
| `2` | Blocked by safety gate (never executed) |
| `3` | Cancelled by user (declined `y/N`, or interrupted) |
| `4` | Executed command exited non-zero or timed out |

## Limitations

- One prompt produces at most one proposed command; there are no agent loops, multi-command plans, plugins, or servers — by design.
- The gate is static string analysis, not a sandbox (see Safety). Exotic obfuscation, `$VAR`-indirect targets, and code hidden inside interpreters/scripts can evade precise classification; those forms are `caution` at best, and confirmation is yours.
- Detached processes (`setsid`/`nohup`) escape timeout/Ctrl-C process-group termination; on timeout the executor kills the whole process tree it can see and reports exit 4.
- Summarization depends on the chosen model; output is redacted and truncated, so summaries can miss detail in very large or unusual output.
- Windows/PowerShell/cmd coverage is best-effort equivalents of the POSIX rules.
- There is no command history. The manual eval baseline (`docs/eval-results.md`) records model accuracy/latency over 30 prompts but is not run in CI (it needs a live key).

## Roadmap

- Publish releases to PyPI from tagged GitHub releases (trusted publishing).
- More safe-list coverage as rules are audited (each new rule with tests).
- Eval tracking: refresh `docs/eval-results.md` per model/provider and watch trends.
- Optional history.

Nothing beyond the above is promised.

## Changing model or key

- **Switch/select provider:** export the new provider's key env var (auto-detection may pick it up with no config change), or pin with `sensei config --model <provider/model>`, then run `sensei doctor`.
- **Rotate a key:** update the exported env var in your shell/profile; no config change needed.
- **Try a model once:** `sensei --model <provider/model> "your prompt"`.

## Development

```bash
uv sync
uv run ruff check .
uv run ruff format --check .
uv run mypy src tests
uv run pytest
```

All unit tests mock LLM/network calls and pass with no API key. The live eval harness (never in CI, never executes proposed commands) is documented in [docs/development.md](docs/development.md).

See also [SECURITY.md](SECURITY.md) (private vulnerability reporting) and [CONTRIBUTING.md](CONTRIBUTING.md).
