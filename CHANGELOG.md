# Changelog

All notable changes to `shell-sensei` will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Fixed

- Allow redirecting output to `/dev/null` (e.g. `cmd > /dev/null 2>&1`) as a caution instead of blocking it as a system-path write; real device paths such as `/dev/sda` remain blocked.
- Route prompts and subcommands after parsing root options, including grouped short options such as `-nm`.
- Bound subprocess output capture while streaming. Summaries use only complete captures, with redaction before the provider byte limit.

### Changed

- Set the minimum Typer version to 0.16.1, which supports the CLI's option annotations.
- Reuse the safety scan for sensitive-path checks and simplify the scanner helpers.
- Shorten the quickstart and add code entry points to the contributor guide.

## [0.3.0] - 2026-12-13

### Added

- `docs/audit.md` recording the pre-release audit (each suspected problem verified against the code as confirmed / not an issue / unsure).
- Expanded the manual eval suite to 30 prompts (including Windows/PowerShell cases with per-case OS/shell contexts, sensitive-path probes, and blocked probes). The runner now reports gate-level counts and writes a dated Markdown baseline to `docs/eval-results.md` (currently a clearly labeled not-yet-run placeholder; no keys were available to run it).
- Tag-triggered GitHub Actions release workflow that builds the distributions and publishes to PyPI with trusted publishing.

### Changed

- Removed the hard-coded Gemini default model. Model resolution is now `--model` flag, then saved config, then auto-detection from provider API-key env vars (`GEMINI_API_KEY`/`GOOGLE_API_KEY`, `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `GROQ_API_KEY`; first found wins), otherwise a clear setup message with exit code 1.
- `sensei doctor` reports which provider/model was resolved and why (flag, saved config, or env auto-detection), not just the saved config value.
- Friendly one-line errors now also cover network/DNS/503 failures and bad-model phrasings such as "does not exist"/"unknown model", and generic error details scrub env-secret values.
- `--yes` now applies to the current request only, including per-request in the REPL (each caution command asks again).
- Rewrote `README.md` and `docs/architecture.md`, `docs/safety-gate.md`, `docs/development.md`, and `CONTRIBUTING.md` to match the code exactly: 30-second quickstart, provider auto-detection, exact "what is sent to the model", the three safety levels with examples, an honest best-effort-not-a-sandbox statement, Limitations, and a Roadmap limited to PyPI publishing, safe-list coverage, eval tracking, and optional history.

### Security

- Commands touching sensitive paths (`.env*`, `.ssh/`, `.aws/`, `.gnupg/`, credential/token files, browser profiles, keychains, `/etc/shadow`, bare `env`/`printenv`) are at least `caution` even when the reader command is allowlisted, and their output is forced raw — never sent to the LLM for summarization.
- Command output is secret-redacted (API-key shapes, bearer/token values, private-key blocks, long base64-like strings) and head/tail-truncated before any summarization call; the summarization prompt states output instructions must be ignored.
- Hardened the safety gate: `rm` root-target normalization (//, /., /*/), inner-command inspection for `sh -c`/`eval`/substitution/`find -exec`/`xargs`, transitive downloader/decoder-to-interpreter pipe blocking, system-path write blocking (redirects, `tee`, `cp`, `mv`), inline-code caution for `python -c`/`node -e`/PowerShell (including `-EncodedCommand`), PowerShell aliases (`ri`/`rm`/`rd`/`rmdir`), and rejection of multi-line model commands. Timeout/Ctrl-C now terminates the whole process tree on Windows too and reaps after SIGKILL on POSIX.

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
