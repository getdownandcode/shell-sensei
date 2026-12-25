# Shell Sensei

Don't remember a terminal command? Open `sensei` in your project and describe what you need. It suggests a command for your shell. **You decide whether to copy it, run it, or change it.**

## Quick start

You need Python 3.10+, Git, [uv](https://docs.astral.sh/uv/) and an API key for one supported provider.

**1. Install the interactive version from `main`:**

```sh
uv tool install "git+https://github.com/getdownandcode/shell-sensei.git@main"
```

For the published release instead, use `pipx install shell-sensei`. The examples below target `main`.

**2. Set up one model.** For example, with Groq in Bash or Zsh:

```sh
# Paste your Groq key at the hidden prompt, then press Enter.
printf 'Groq API key: '; read -rs GROQ_API_KEY; printf '\n'
export GROQ_API_KEY
sensei config --model groq/openai/gpt-oss-120b
```

The config saves only the model name. To use another provider, set its key instead: `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, or `GEMINI_API_KEY` (also accepts `GOOGLE_API_KEY`). Then run `sensei config --model <provider/model>` with a model your account can access. If setup fails, `sensei doctor` checks the key and contacts the provider.

**3. Start in the directory where you want to work:**

```sh
sensei
```

## What a session looks like

```text
sensei> last five commits, short version
git log -5 --oneline
Copy [c] / Run [r] / Skip [s] / Or type a correction

sensei> actually only three
git log -n 3 --oneline
Copy [c] / Run [r] / Skip [s] / Or type a correction
```

Example output is shortened. Type **`c`** to copy (native clipboard on macOS, manual copy elsewhere), **`r`** to run in this directory, or **`s`** to discard. If Sensei asks a question, answer in the same session. Type `exit` when done.

## Safety and privacy

- **Interactive mode never runs a suggestion automatically.** Caution commands need confirmation even to copy. Blocked or sensitive suggestions are withheld. Always read the command yourself.
- **One-shot mode is different:** `sensei "…"` can run a safe command immediately. Use `sensei --dry-run "show disk usage"` to preview only.
- Your model provider receives the request, current directory, OS, shell and available tool names. After a run it may also receive redacted output for a summary. Use `sensei --interactive --raw` to keep output local; the request still goes to the provider.

## Learn more

[Provider and CLI reference](docs/development.md#model-selection) · [Saved recipes](docs/development.md#recipes) · [Safety rules](docs/safety-gate.md) · [Architecture and data flow](docs/architecture.md) · [Evaluation results](docs/eval-results.md)

[Contribute](CONTRIBUTING.md) · [Report a security issue](SECURITY.md) · [MIT license](LICENSE)
