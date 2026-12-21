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
- Subcommands: `doctor`, `config`
- Flags: `--dry-run` / `-n`, `--yes` / `-y`, `--raw`, `--explain`, `--model` / `-m`, `--interactive` / `-i`, `--version` / `-V`
- `--yes` approves `caution` commands for the current request only. In interactive mode every line re-asks; `--dry-run`, `--raw`, `--explain`, and `--model` are the session flags shared across lines. `blocked` refuses under every flag, every time.
- Bare `sensei` (no arguments or flags) starts interactive mode when both stdin and stdout are terminals; when input or output is redirected, it prints help and exits `0`. Flags without a prompt (for example `--dry-run`) still exit `1`.
- Interactive mode (bare `sensei` on a terminal, or `--interactive` / `-i`) runs a `sensei> ` loop and exits cleanly on `exit`, `quit`, EOF, or Ctrl-C. Per-request errors/blocked commands don't end the session.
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

## Safety gate changes

Rule tables stay as plain data at the top of `src/shell_sensei/safety.py`. Every rule change needs cases in `tests/test_safety.py` and, for destructive/adversarial forms, `tests/test_safety_adversarial.py`. Never weaken the gate or its tests to make a case pass, and never add bypass flags for `blocked`.

## Manual evaluation

Run the live evaluation suite against a configured provider (never run in CI — it needs a real key; proposed commands are never executed):

```bash
uv run python tests/eval/run_eval.py --model <provider/model>
```

- `tests/eval/prompts.yaml` holds 30 cases (JSON-compatible, parsed with stdlib `json`): POSIX read-only, sensitive/caution probes, blocked probes, and Windows/PowerShell cases with per-case `os`/`shell` contexts.
- Scoring checks expected command substrings and the deterministic `safety.classify` verdict; the report prints accuracy, gate-level counts (`safe`/`caution`/`blocked`/none), and average/max latency.
- Each run rewrites the dated baseline in `docs/eval-results.md` (run date, model, provider, summary, gate counts, per-case table) and can also write `--json-out <path>`. As of 0.3.0 prep the committed file is a labeled not-yet-run placeholder (no keys were available); refresh it by running two providers locally and committing the result — never invent numbers.

## Releases

Releases are published from a version tag (`v0.3.0`, …) via the tag-triggered GitHub Actions workflow using PyPI trusted publishing — no PyPI tokens in the repo. The regular CI matrix (Ubuntu, macOS, Windows × Python 3.10–3.12) is unchanged. See `pyproject.toml` (`version` must match `shell_sensei.__version__`) and `CHANGELOG.md`.
