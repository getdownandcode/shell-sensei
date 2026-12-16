# Contributing to shell-sensei

Read [AGENTS.md](AGENTS.md) and the [development guide](docs/development.md) before changing the code. Open an issue for feature ideas and use the [security policy](SECURITY.md) for vulnerability reports.

## Get started

From the checkout, run `uv sync` and `uv run sensei --help`. The tests mock provider calls and run without an API key.

## Find your way around

- Start at [`cli.py`](src/shell_sensei/cli.py) and follow `_process_prompt` to see how proposals, safety checks, confirmation, execution, and summaries fit together.
- Read [`safety.py`](src/shell_sensei/safety.py) and the [safety guide](docs/safety-gate.md) for verdict rules. Keep the rule tables as plain data. Add classification tests in [`test_safety.py`](tests/test_safety.py) and cover adversarial or destructive forms in [`test_safety_adversarial.py`](tests/test_safety_adversarial.py). Blocked commands always stay blocked.
- See [`executor.py`](src/shell_sensei/executor.py) for subprocesses and output capture, and [`llm.py`](src/shell_sensei/llm.py) for proposals, redaction, and summaries. Only `llm.py` imports LiteLLM, lazily. Keep API keys in environment variables and out of logs and config.

Keep patches focused, ask before adding dependencies, and update the user docs when behavior changes. The [architecture guide](docs/architecture.md) explains the module boundaries.

## Before opening a pull request

```bash
uv run ruff check .
uv run ruff format --check .
uv run mypy src tests
uv run pytest
```

Add tests with your change. The [manual eval](docs/development.md#manual-evaluation) uses a real provider key and only checks proposals. Commit real, dated results from the runner when you update the baseline. When changing a suggested model ID, record how you verified it against LiteLLM.
