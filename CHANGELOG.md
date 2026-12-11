# Changelog

All notable changes to `shell-sensei` will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

- Add manual live-evaluation prompt suite and runner (`tests/eval/prompts.yaml`, `tests/eval/run_eval.py`) with mocked unit tests (`tests/test_eval.py`).
- Implement the CLI orchestration (`cli.py`) with multiword prompt routing alongside `doctor` and `config` subcommands, flags (`--dry-run`/`-n`, `--yes`/`-y`, `--raw`, `--explain`, `--model`/`-m`, `--version`/`-V`), safety-gate enforcement, `reads_only=False` escalation, and exit codes.
- Add `key_setup_hint()` (`doctor.py`) to print shell-specific env-var placeholder export templates without ever storing or echoing secrets.
- Add unit tests for CLI flows and API-key setup hints (`tests/test_cli.py`, `tests/test_doctor.py`).
- Add `AppConfig` and TOML config persistence (`config.py`) using `platformdirs` with no-secrets storage.
- Add lazy `litellm` client (`llm.py`) with JSON command proposal validation, one-shot retry, output summarization, model ping, and friendly error mapping.
- Add diagnostic checks and report formatting (`doctor.py`) for config, provider API-key environment variables, model reachability, and runtime environment.
- Add unit tests for config, LLM integration, and doctor diagnostics (`tests/test_config.py`, `tests/test_llm.py`, `tests/test_doctor.py`).
- Initial project scaffolding, documentation, and CI setup.
