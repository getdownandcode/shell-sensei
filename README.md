# shell-sensei

Forget the command, not what you want to do. Shell Sensei turns plain English into a reviewed command for your OS and shell that you can copy, refine, or deliberately run.

## Quickstart

Install with [pipx](https://pipx.pypa.io/) or run `uv tool install shell-sensei`.

```bash
pipx install shell-sensei
export OPENAI_API_KEY='YOUR_KEY_HERE'
sensei config --model openai/gpt-4o-mini
sensei doctor
sensei
```

Inside the session, describe the task and use ordinary language to correct it:

```text
sensei> last five commits shorter version pls
git log -5 --oneline
  why       Five commits, one line each.
  safety    safe
Copy [c] / Run [r] / Skip [s] / Or type a correction
sensei> actually 3
git log -3 --oneline
...
sensei> c
Copied to clipboard.
```

Illustrative output. Copy uses macOS clipboard support (with a manual-copy fallback on other systems); Run executes the reviewed command in the current directory, while Skip clears the candidate. No automatic execution in interactive mode. Type `exit` to leave. With redirected input or output, bare `sensei` prints help; explicit `--interactive` starts a session with flags.

For existing scripts and one-shot requests, `sensei --dry-run "show the current working directory"` previews without executing. One-shot requests **without** `--dry-run` retain their existing execution behavior.

## How commands are handled

| Verdict | Interactive | One-shot |
| --- | --- | --- |
| `safe` | Copy or explicitly Run. | Runs automatically. |
| `caution` | Explicit approval to Copy or Run. | Asks for confirmation. |
| `blocked` | Candidate withheld. | Refuses execution even with `--yes`. |

Interactive mode also withholds sensitive, credential-bearing and invalid candidates. Clipboard text has no newline, and copying never runs a command. Commands are tailored to the detected shell; review them again if pasting elsewhere.

The rules analyze command text and provide a best-effort guardrail. Review the command before approving it. Use `--dry-run` to preview, `--explain` to see the flag breakdown, and `--raw` to keep command output local. See the [safety rules](docs/safety-gate.md) for details.

The provider receives your prompt, OS, shell, working directory, and detected tool names when proposing a command. For summaries, it also receives the exit status and a size-limited, redacted copy of complete output. Output from sensitive commands and incomplete captures stays local. Redaction is best effort, so use `--raw` when working with private data. See [what is sent to the model](docs/architecture.md#what-is-sent-to-the-model).

## Providers and commands

Model selection checks `--model`, then the saved model, then the supported API-key environment variables. API keys belong in your environment. `sensei config` saves the model name.

| Provider | Environment variable | Example model |
| --- | --- | --- |
| Gemini | `GEMINI_API_KEY` or `GOOGLE_API_KEY` | `gemini/gemini-2.5-flash` |
| OpenAI | `OPENAI_API_KEY` | `openai/gpt-4o-mini` |
| Anthropic | `ANTHROPIC_API_KEY` | `anthropic/claude-haiku-4-5` |
| Groq | `GROQ_API_KEY` | `groq/openai/gpt-oss-20b` |

Run `sensei config --show` to see the active model and `sensei --help` for flags. The [CLI contract](docs/development.md#cli-contract) documents exit codes and interactive behavior.

## Saved recipes

Preview, list, or deliberately save literal named commands in a local TOML file without executing them or calling a model:

```bash
sensei recipes save git-status "git status -s" --file ./recipes.toml
sensei recipes list --file ./recipes.toml
sensei recipes preview git-status --file ./recipes.toml
```

`sensei recipes save` previews the exact name, command, and target, then requires explicit confirmation. It rejects duplicate names and refuses blocked, sensitive, or credential-bearing commands while preserving existing recipes and comments.

## Develop from source

```bash
git clone https://github.com/getdownandcode/shell-sensei.git
cd shell-sensei
uv sync
uv run sensei --version
```

Read the [contributing guide](CONTRIBUTING.md) to find your way around the code and run the checks. Report security issues through the channel in the [security policy](SECURITY.md). Shell Sensei is [MIT licensed](LICENSE).
