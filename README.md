# shell-sensei

A fast, safe, provider-agnostic natural-language shell assistant.

## What It Does

`shell-sensei` turns a plain-English request into a single shell command tailored to your OS, shell, and installed tools:

```text
plain-English prompt
  -> LLM proposes ONE command
  -> deterministic safety gate classifies it (safe / caution / blocked)
  -> auto-run (safe) or y/N confirm (caution) with live streaming output
  -> plain-English summary of the result
```

The LLM proposes; deterministic Python code (`safety.py`) decides whether the command may run.

## Install from Source

`shell-sensei` is installed from source with `uv` (no PyPI or standalone installer package is published yet):

```bash
git clone https://github.com/getdownandcode/shell-sensei.git
cd shell-sensei
uv sync
uv run sensei --version
```

Both `sensei` and `shell-sensei` console scripts are installed in the `uv` environment. Run commands via `uv run sensei ...` inside the repository (or activate `.venv` to invoke `sensei` directly).

## Quickstart

### 1. Get an API key

Obtain an API key from your preferred model provider. The default configured model uses Google Gemini, and any provider/model supported by `litellm` works.

### 2. Put the key in your shell environment only

Set your key in an environment variable in your own shell—**never** paste an API key into `sensei`, `config.toml`, source files, or chat:

| Provider | Environment Variable | Model Prefix Example |
| --- | --- | --- |
| Google Gemini | `GEMINI_API_KEY` (or `GOOGLE_API_KEY`) | `gemini/gemini-3.5-flash-lite` |
| OpenAI | `OPENAI_API_KEY` | `openai/gpt-4o-mini` |
| Anthropic | `ANTHROPIC_API_KEY` | `anthropic/claude-3-5-sonnet` |
| Groq | `GROQ_API_KEY` | `groq/llama-3.3-70b` |

Replace `YOUR_KEY_HERE` with your real key:

```bash
# bash / zsh
export GEMINI_API_KEY='YOUR_KEY_HERE'
```

To persist it across terminals, add that `export` line to `~/.zshrc` (or `~/.bashrc`) and restart or `source` your shell. Other shells:

```fish
# fish
set -x GEMINI_API_KEY 'YOUR_KEY_HERE'
```

```powershell
# PowerShell
$env:GEMINI_API_KEY="YOUR_KEY_HERE"
```

```bat
:: Windows cmd
set GEMINI_API_KEY=YOUR_KEY_HERE
```

Rotating a key only requires updating that exported environment variable in your shell session or profile file.

### 3. Choose your model

The default model is `gemini/gemini-3.5-flash-lite`.

- Set your default permanently via the interactive wizard or `--model` (copy the exact model ID verbatim from your provider's docs):

```bash
uv run sensei config
uv run sensei config --model openai/gpt-4o-mini
```

- Override the model for a single command without changing config:

```bash
uv run sensei --model anthropic/claude-3-5-sonnet "list recent git tags"
```

`sensei config` never asks for or stores an API key—it saves only the model string and prints the copy-paste shell export template for that provider and your shell.

### 4. Verify your setup

```bash
uv run sensei doctor
```

`doctor` checks config loading, confirms whether the expected API key environment variable is set (by name only, never printing secret values), runs a live model ping, and reports your OS, shell, working directory, and detected tools.

### 5. Use it

```bash
# Preview a proposed command and safety classification without executing it
uv run sensei --dry-run "delete old.log in this folder"

# Read-only safe commands auto-run with live streaming output and a summary
uv run sensei "show disk usage by folder"
uv run sensei show the last 5 git commits

# Show per-flag explanations alongside the command plan
uv run sensei --explain "find python files in src"
```

### Interactive mode

Launch a continuous `sensei> ` prompt session with `--interactive` (`-i`)—or `uv run sensei --interactive` inside the repo:

```bash
uv run sensei --interactive
```

The banner prints once at startup, and you can enter requests line by line. Any session flags passed at launch (`--dry-run`, `--yes`, `--raw`, `--explain`, `--model`) apply to every line. Per-request errors or `blocked` commands are reported without ending the session; type `exit` or `quit` (or press `Ctrl-D` / `Ctrl-C`) to leave.

## CLI Flags & Subcommands

Place root flags before the prompt:

| Flag | Short | Effect |
| --- | --- | --- |
| `--dry-run` | `-n` | Propose and safety-check the command without executing it |
| `--yes` | `-y` | Skip `y/N` confirmation for `caution` commands (`blocked` still refuses) |
| `--raw` | | Stream command output live without calling the LLM to summarize it |
| `--explain` | | Show per-flag breakdown (`flag_breakdown`) in the command plan |
| `--model` | `-m` | Override the configured `provider/model` for this request |
| `--interactive` | `-i` | Start an interactive `sensei> ` loop (`exit`/`quit` to leave) |
| `--version` | `-V` | Print the `shell-sensei` version and exit |

Subcommands:

- `sensei doctor` — Run config, API-key env var, live model ping, and environment diagnostics.
- `sensei config` — Interactively set the default `provider/model`.
- `sensei config --show` — Show config file path, configured model, and key export template.
- `sensei config --model <provider/model>` — Persist a new default model without prompting.

## Exit Codes

| Code | Meaning |
| --- | --- |
| `0` | Success (command completed, clarification requested, `--dry-run`, `doctor` ok, or `config`) |
| `1` | Error (config, LLM, invalid input, missing prompt, or `doctor` reported an error) |
| `2` | Blocked by safety gate (never executed under any flag) |
| `3` | Cancelled by user (declined `caution` prompt or interrupted with Ctrl-C) |
| `4` | Executed command exited non-zero or timed out |

## Safety & Privacy

- **Hard gate:** `blocked` commands (destructive root/system `rm`, raw disk tools, `curl|sh` pipes, power commands, etc.) exit `2` and never execute under `--yes` or `--dry-run`.
- **Confirmation by default:** `caution` commands require explicit `y/N` confirmation unless `--yes` is given. Unrecognized commands default to `caution`, and if the model sets `reads_only=False` on a `safe` command, the CLI escalates it to `caution`.
- **Minimal prompt context:** Only your prompt, OS, shell name, current working directory, and matching tool names from a fixed probe list are sent to the model—never environment variables, directory listings, or file contents.
- **No stored secrets or telemetry:** API keys are read strictly from environment variables, never saved to config or logged, and no telemetry is collected.

See [docs/safety-gate.md](docs/safety-gate.md) and [docs/architecture.md](docs/architecture.md) for details.

## Changing Model or Key Recipes

- **Switch providers:** Export the new provider's API key env var in your shell, run `uv run sensei config --model <provider/model>`, and verify with `uv run sensei doctor`.
- **Rotate an API key:** Export the new key value in your shell (and update `~/.zshrc` or `~/.bashrc`), then re-run `uv run sensei doctor`. No `config.toml` changes are needed.
- **Test another model once:** Pass `uv run sensei --model <provider/model> "your prompt"`.

## Development

```bash
uv sync
uv run ruff check .
uv run ruff format --check .
uv run mypy src tests
uv run pytest
```

All unit tests mock LLM and network calls and pass with no API key.

To run the manual live-evaluation benchmark against a real provider (never run in CI; never executes proposed commands):

```bash
uv run python tests/eval/run_eval.py --model <provider/model>
```

See [docs/development.md](docs/development.md), [SECURITY.md](SECURITY.md), and [CONTRIBUTING.md](CONTRIBUTING.md).
