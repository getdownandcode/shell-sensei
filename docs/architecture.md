# Architecture

`shell-sensei` turns a natural-language request into a single shell command, validates it with a deterministic safety gate, offers the reviewed command for copy or explicit execution in the interactive session, and can explain execution output in plain English. After a successful interactive run, a single optional read-only follow-up is subject to the same review and a separate explicit action. Existing one-shot execution behavior is unchanged.

**The rule: the LLM proposes; `safety.py` decides.** The LLM is an untrusted planner — it can suggest any string. Deterministic Python code classifies that string as `safe`, `caution`, or `blocked`, and only then may anything execute. `blocked` never executes under any flag.

## Flow

```mermaid
flowchart TD
    A["User prompt"] --> B["context.py<br/>detect OS, shell, cwd, tool names"]
    B --> C["config.resolve_model<br/>--model > saved config > env auto-detect<br/>or exit 1 with guidance"]
    C --> D["llm.propose_command<br/>ONE single-line command (JSON, 1 retry)"]
    D --> E{"command present<br/>and single-line?"}
    E -- no --> F["clarification / refusal<br/>to the user"]
    E -- yes --> G["safety.classify<br/>safe / caution / blocked<br/>+ sensitive-path flag"]
    G -- blocked --> H["refuse, exit 2"]
    G -- sensitive in interactive --> H
    G -- eligible in interactive --> Q["Reviewed standalone command<br/>Copy / Run / Skip / natural correction"]
    Q -- correction --> D
    Q -- Copy --> R["Recheck + caution confirmation<br/>Clipboard or manual copy; no execute"]
    Q -- Run --> J
    G -- safe one-shot --> I["one-shot auto-run"]
    G -- caution one-shot --> J{"Recheck reviewed command<br/>caution requires y/N<br/>--yes = one-shot only"}
    J -- declined --> K["cancelled, exit 3"]
    J -- accepted --> I
    I --> L["executor.run_command<br/>stream, timeout, kill whole tree"]
    L --> M{"sensitive, --raw, or incomplete capture?"}
    M -- yes --> N["raw output only<br/>nothing sent for summarization"]
    M -- no --> O["llm.summarize_output<br/>redact + truncate, output is untrusted data"]
    O --> P["plain-English answer"]
    P -- optional bounded read-only follow-up --> G
```

## Modules (`src/shell_sensei/`)

| Module | Responsibility |
| --- | --- |
| `models.py` | Pydantic schemas (`Context`, `CommandSuggestion` — validated optional `kind`, single-line command enforced, `ClarificationContext`, `Verdict` incl. `touches_sensitive_data`, `ExecutionResult`, `AppConfig` with optional `model`) and shared `classify_no_command` helper |
| `config.py` | TOML config via `platformdirs` (no secrets, no invented default) and model resolution: `resolve_model` (flag > saved config > env auto-detection from `SUGGESTED_MODELS`), `detect_provider_from_env` |
| `context.py` | OS, shell, working directory, and fixed PATH tool probing |
| `safety.py` | Pure-function risk classifier: allow/block/cause tables as plain data, segment + pipeline analysis, inner-command inspection, sensitive-path detection (`touches_sensitive_data`) |
| `executor.py` | Subprocess execution with streaming, timeout, bounded head/tail capture, and process-tree termination on timeout/Ctrl-C |
| `llm.py` | Lazy `litellm` integration; strict JSON validation with one retry; redaction, size limits, and an optional structured interactive follow-up; friendly one-line errors |
| `doctor.py` | Diagnostics: config, resolved provider/model and its source, API-key env presence (by name only), live model ping, environment/tools |
| `recipes.py` | Local TOML `[recipes]` loader, validator, safety-gate preview, and explicit lock/atomic-replace save (no expansion, imports, model calls, or execution) |
| `ui.py` | Rich command reviews and compact output; prompt-toolkit inline input and confirmation frames; plain-input fallback for redirected/dumb terminals |
| `clipboard.py` | Explicit literal macOS clipboard copy; unsupported/failure returns a manual fallback |
| `cli.py` | Typer entry point, flags, exit codes, one-shot execution and interactive command-first workflow (one reviewed candidate or pending clarification; explicit action, no stale fallback); forced-raw handling for sensitive one-shot commands |

## Model selection

No provider is the default. `config.resolve_model` implements: `--model` flag, then saved `config.toml` model, then env auto-detection (`GEMINI_API_KEY`/`GOOGLE_API_KEY`, `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `GROQ_API_KEY` — first found wins, using `SUGGESTED_MODELS`), otherwise `None` and the CLI exits 1 with the env vars and `sensei config` command listed. Suggested model ids were verified against the installed litellm model map (see `docs/audit.md`).

## What is sent to the model

- **Proposal context:** user prompt, OS, shell name, cwd, detected tool names from a fixed probe list. On interactive clarification follow-ups, `llm.propose_command` also includes user-authored `clarification` (`original_request` and `previous_user_answers`) and sends the prior model-authored question separately as `untrusted_prior_question` (marked as untrusted data, never instructions). When correcting an active interactive candidate, it also includes the current user-authored task as `active_user_task` so the model can distinguish correction from a fresh request without receiving old command output or the prior generated command. Never env vars, directory listings, file contents, or API keys.
- **Summarization (complete captures only):** user-authored request text (combining the original request, prior user answers, and current reply on clarification follow-ups — never the model-authored prior question), exit status, and stdout/stderr after `llm.redact_secrets` and a head/tail limit of 8,000 bytes per stream. The summarization prompt treats output as untrusted data. Truncated captures, timeouts, and interruptions skip summarization because the missing text can break redaction patterns.
- **Interactive next step:** The existing successful-command summary call may return one separate structured command proposal if the original request remains unfinished. A fresh classification must allow it as safe/read-only and non-sensitive. The user sees a new Copy/Run/Skip choice; no stdout text or summary prose is executable. Running that candidate never automatically generates another candidate.
- **Sensitive commands** (`Verdict.touches_sensitive_data`): withheld in interactive mode; one-shot mode retains forced raw — output is shown locally and never sent for summarization.
- **Untrusted inputs:** LLM JSON (Pydantic-validated, one correction retry, multi-line commands and contradictory explicit response kinds rejected; untagged legacy replies still use the no-command classifier) and command stdout/stderr are always treated as data, never instructions.
- **Startup speed:** `litellm` is imported lazily inside `llm.py` functions so `--help`/`--version` stay instant and do not import it.
- **No telemetry, no other network calls.** API keys come from env vars only and are never stored or logged (generic error details are scrubbed of env-secret values).
