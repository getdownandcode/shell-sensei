# Changelog

All notable changes to `shell-sensei` will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

- Add `AppConfig` and TOML config persistence (`config.py`) using `platformdirs` with no-secrets storage.
- Add lazy `litellm` client (`llm.py`) with JSON command proposal validation, one-shot retry, output summarization, model ping, and friendly error mapping.
- Add diagnostic checks and report formatting (`doctor.py`) for config, provider API-key environment variables, model reachability, and runtime environment.
- Add unit tests for config, LLM integration, and doctor diagnostics (`tests/test_config.py`, `tests/test_llm.py`, `tests/test_doctor.py`).
- Initial project scaffolding, documentation, and CI setup.
