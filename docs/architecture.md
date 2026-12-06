# Architecture

`shell-sensei` turns a natural-language request into a single shell command, validates it with a deterministic safety gate, runs it safely, and explains the output in plain English.

## Pipeline

```text
prompt
  -> context.py    detect OS, shell, cwd, installed tools   (deterministic)
  -> llm.py        propose one CommandSuggestion (JSON)     (LLM, untrusted planner)
  -> safety.py     classify as safe / caution / blocked     (deterministic gate)
  -> cli.py        auto-run, prompt user, or refuse
  -> executor.py   stream output with timeout & truncation  (deterministic)
  -> llm.py        summarize output in plain English        (LLM, optional)
```

The LLM decides *what* to propose; deterministic Python code decides *whether* it can run.

## Modules (`src/shell_sensei/`)

| Module | Responsibility |
| --- | --- |
| `models.py` | Pydantic schemas (`Context`, `CommandSuggestion`, `Verdict`, `ExecutionResult`, `AppConfig`) |
| `context.py` | OS, shell, working directory, and fixed PATH tool probing |
| `safety.py` | Pure-function command risk classifier (`safe`, `caution`, `blocked`) |
| `executor.py` | Subprocess execution with streaming output, Ctrl-C handling, timeout, and head/tail capture |
| `llm.py` | Lazy `litellm` integration, JSON validation with one retry, friendly error mapping |
| `config.py` | TOML config loading/saving via `platformdirs` and first-run setup |
| `doctor.py` | Environment diagnostics (config, env API key, model reachability, tools) |
| `ui.py` | Rich panels, prompts, and the `SHELL-SENSEI` ANSI startup banner |
| `cli.py` | Typer CLI entry point, flags, exit codes, and workflow orchestration |

## LLM Privacy & Trust Boundary

- **Sent to the model:** user prompt, OS, shell, current working directory, and detected tool names from a fixed list. Never environment variables, file listings, or file contents.
- **Startup speed:** `litellm` is imported lazily inside `llm.py` functions so `--help` and `--version` stay instant.
- **Untrusted outputs:** Both the LLM JSON response (validated via Pydantic with one correction retry) and command stdout/stderr (truncated head + tail) are treated as untrusted data.
