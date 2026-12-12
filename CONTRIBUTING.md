# Contributing to shell-sensei

Thank you for contributing! Please read `docs/` and `AGENTS.md` before making changes.

## Local Development

This project uses [`uv`](https://docs.astral.sh/uv/) for dependency and virtual environment management:

```bash
uv sync
uv run ruff check .
uv run ruff format --check .
uv run mypy src tests
uv run pytest
```

All four checks must pass. Tests mock all LLM/network calls and pass with no API key. Please ask before adding any dependency (dev or runtime); prefer the standard library.

## Safety Gate Rules

- `src/shell_sensei/safety.py` keeps its command rule tables as plain data structures at the top of the file.
- Any change to `safety.py` must include corresponding cases in `tests/test_safety.py` and, for adversarial/destructive forms, `tests/test_safety_adversarial.py`.
- Never weaken the gate or loosen tests to make a case pass; tighten rules instead.
- Never add override flags or bypass paths for `BLOCKED` commands.
- Only `llm.py` imports `litellm`, lazily inside functions. API keys come from environment variables only — never stored or logged.

## Docs and eval

- Docs must match the code: if you change model resolution, flags, exit codes, redaction, or gate behavior, update `README.md` and `docs/` in the same change.
- The live eval suite (`tests/eval/`) is manual-only (needs a real key, never run in CI). If you run it, commit the regenerated `docs/eval-results.md` with its real dated numbers — never hand-edit results.
- Suggested model ids in `config.SUGGESTED_MODELS` must be verified against litellm (model map or a live call) before changing; note what you verified in the commit message.
