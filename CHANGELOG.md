# Changelog

All notable changes to `shell-sensei` will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.2.0] - 2026-12-12

### Added

- Interactive REPL mode (`--interactive` / `-i`) with a `sensei> ` prompt loop, single startup banner, shared session flags, per-request error/safety isolation, and clean exit via `exit`, `quit`, `Ctrl-D`, or `Ctrl-C`.

## [0.1.0] - 2026-12-11

### Added

- Initial project scaffolding, architecture/safety/development documentation, and cross-platform CI workflow (`ruff`, `mypy`, `pytest`, CLI smoke test).
- Deterministic runtime context detection (`context.py`) for OS, shell, current working directory, and fixed PATH tool probing.
- Deterministic command safety gate (`safety.py`) classifying commands into `safe`, `caution`, and `blocked` across POSIX and Windows shells.
- Subprocess command executor (`executor.py`) with live streaming output, timeout handling, Ctrl-C process-group cleanup, and head/tail truncation.
- Rich terminal UI helpers (`ui.py`) including the `SHELL-SENSEI` ANSI/ASCII startup banner, command plan display, confirmation prompt, and answer/error formatting.
- TOML configuration persistence (`config.py`) via `platformdirs` with strict no-secrets storage.
- Lazy `litellm` integration (`llm.py`) with Pydantic JSON validation, one-shot retry, output summarization, model ping, and friendly error mapping.
- Diagnostic checks, report formatting, and shell-specific placeholder key setup hints (`doctor.py`) for config, provider API-key environment variables, model reachability, and runtime tools.
- Full Typer CLI (`cli.py`) supporting `sensei` / `shell-sensei` multiword prompts, `--dry-run`/`-n`, `--yes`/`-y`, `--raw`, `--explain`, `--model`/`-m`, `--version`/`-V`, `doctor`, `config`, `reads_only=False` escalation, and contract exit codes.
- Manual live-evaluation prompt suite and runner (`tests/eval/prompts.yaml`, `tests/eval/run_eval.py`) alongside full mocked unit test coverage across `tests/`.
