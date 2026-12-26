# Changelog

All notable changes to `shell-sensei` will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.3.0] - 2026-12-26

### Added

- Bare `sensei` launches a real interactive input with command review, Copy, Run, Skip, corrections, and clarification.
- A successful command can offer one separately reviewed read-only follow-up. Local recipes support save, list, and preview.
- Expanded offline regression fixtures and opt-in live product and stress suites with bounded, reviewed command alternatives.
- Tag-triggered PyPI trusted publishing and updated uv and pipx quickstart.

### Changed

- Refined terminal layout, long-command wrapping, input, and explicit caution confirmations.
- Improved provider diagnostics, model selection and error handling; refreshed Gemini and Groq suggestions.
- Reduced executor output-handling overhead and simplified repeated helpers. See [measured results](docs/eval-results.md) for the bounded benchmark.
- Improved POSIX/Windows command routing, timeout, interruption and cleanup.

### Fixed

- Corrected follow-up approval and command confirmation behavior.
- Represented a leading awk literal tab field separator using equivalent printable Bash/Zsh syntax, preserving argument bytes. Other nonprintable commands remain rejected.
- Fixed false-positive safety classifications and credential handling, including local Docker PostgreSQL environment references, sensitive paths and output redaction.
- Hardened JSON parsing, subprocess capture, config input and writes, and evaluation grading. Added validated response kinds with legacy fallback and an explicit Git history count check.

### Security

- Interactive commands require an explicit Run choice. Blocked or credential-bearing commands remain withheld; sensitive output is kept away from the provider.
- The safety gate remains a best-effort guard, not a sandbox. Review commands before approving them.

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
