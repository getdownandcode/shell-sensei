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

## CLI Contract

- Entry points: `shell-sensei` and `sensei`
- Subcommands: `doctor`, `config`
- Flags: `--dry-run` / `-n`, `--yes` / `-y`, `--raw`, `--explain`, `--model`, `--version`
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

`tests/eval/run_eval.py --model <provider/model>` runs `tests/eval/prompts.yaml` against a live provider to measure command accuracy and latency (never run in CI).
