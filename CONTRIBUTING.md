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

## Safety Gate Rules

- `src/shell_sensei/safety.py` keeps its command rule tables as plain data structures at the top of the file.
- Any change to `safety.py` must include corresponding parametrized test cases in `tests/test_safety.py`.
- Never add override flags or bypass paths for `BLOCKED` commands.
