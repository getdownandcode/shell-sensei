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

## Trying the CLI Locally

API keys come strictly from your shell environment (never `config.toml`). For example, export `GEMINI_API_KEY` (or another provider's key) in your shell, then run:

```bash
uv run sensei config --show
uv run sensei config --model <provider/model>
uv run sensei doctor
uv run sensei --dry-run "show disk usage by folder"
```

## CLI Contract

- Entry points: `shell-sensei` and `sensei`
- Subcommands: `doctor`, `config`
- Flags: `--dry-run` / `-n`, `--yes` / `-y`, `--raw`, `--explain`, `--model` / `-m`, `--interactive` / `-i`, `--version` / `-V`
- Interactive mode (`--interactive` / `-i`) runs a `sensei> ` loop with shared launch flags and exits cleanly on `exit`, `quit`, `EOF`, or `KeyboardInterrupt`.
- Exit codes:
  - `0` success
  - `1` error (config/LLM/input failure)
  - `2` blocked by safety gate
  - `3` cancelled by user
  - `4` executed command exited non-zero or timed out

## Configuration & Secrets

- Config path: OS user config dir via `platformdirs` (`config.toml`).
- API keys are read strictly from environment variables (`GEMINI_API_KEY`, `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `GROQ_API_KEY`, etc.) and are never stored in config files or logs.
- No telemetry is collected anywhere.

## Manual Evaluation

Run the live evaluation suite against a configured provider (never run in CI):

```bash
uv run python tests/eval/run_eval.py --model <provider/model>
```

- `tests/eval/prompts.yaml` stores JSON-compatible YAML parsed with Python's standard-library `json` module (no extra dependency required).
- Scoring checks expected command substring matches and deterministic `safety.classify` verdicts (`safe` / `caution` / `blocked`).
- Proposed commands are never executed by the harness.
- Results print to stdout, and `--json-out <path>` optionally writes a machine-readable JSON report.
