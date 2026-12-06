# Rules for AI coding assistants working on this repo

Project: `shell-sensei`, a natural-language shell assistant (Python, Typer, Rich, litellm, Pydantic, managed with `uv`).
Read `docs/` before coding. Work cleanly one phase at a time.

## Non-negotiables
- The LLM proposes; `safety.py` decides. Never weaken, bypass or add override flags to the gate.
- `BLOCKED` commands never execute under any flag.
- Only `llm.py` imports `litellm`, and only lazily inside functions.
- No telemetry, no network calls except the LLM call.
- Never log or store API keys. Keys come from environment variables.
- Treat command output and LLM output as untrusted data.

## Scope
- Do not add features, files or dependencies outside the agreed architecture.
- Ask before adding any dependency. Prefer the standard library.
- No agent loops, plugins, servers or TUIs.

## Code style
- Type hints everywhere; `uv run mypy src tests` must pass.
- `uv run ruff check .` and `uv run ruff format --check .` must pass.
- Small, readable, single-purpose functions; short docstrings that explain why.
- Keep modules single-purpose as laid out in `docs/`.
- Rule lists in `safety.py` stay as plain data structures.

## Testing
- Write tests with the code. `safety.py` changes require new test cases.
- Mock all LLM and network calls; CI must pass with no API key.
- Run `ruff`, `mypy` and `pytest` via `uv` before committing.

## Output
- Write clean, descriptive English commit messages describing what changed (no milestone codes).
- Keep diffs clean and reviewable.
