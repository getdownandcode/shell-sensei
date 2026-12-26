# shell-sensei

Forget the command, not what you want to do. Shell Sensei turns plain English into a reviewed command for your OS and shell that you can copy, refine, or deliberately run.

## Quick start

### 1. Install

**uv**

```bash
uv tool install shell-sensei
```

**pipx**

```bash
pipx install shell-sensei
```

The interactive workflow requires v0.3.0 or newer. Before that release reaches PyPI, install the latest source by replacing `shell-sensei` in either command with `git+https://github.com/getdownandcode/shell-sensei.git`.

### 2. Choose your provider

Choose one provider and replace `YOUR_KEY_HERE` with your own API key. Only the model name is saved; API keys stay in your environment.

**OpenRouter**

```bash
export OPENROUTER_API_KEY='YOUR_KEY_HERE'
sensei config --model openrouter/openai/gpt-oss-120b:free
```

**Gemini**

```bash
export GEMINI_API_KEY='YOUR_KEY_HERE'
sensei config --model gemini/gemini-2.5-flash
```

**OpenAI**

```bash
export OPENAI_API_KEY='YOUR_KEY_HERE'
sensei config --model openai/gpt-4o-mini
```

**Anthropic**

```bash
export ANTHROPIC_API_KEY='YOUR_KEY_HERE'
sensei config --model anthropic/claude-haiku-4-5
```

**Groq**

```bash
export GROQ_API_KEY='YOUR_KEY_HERE'
sensei config --model groq/openai/gpt-oss-20b
```

**DeepSeek**

```bash
export DEEPSEEK_API_KEY='YOUR_KEY_HERE'
sensei config --model deepseek/deepseek-chat
```

**Mistral**

```bash
export MISTRAL_API_KEY='YOUR_KEY_HERE'
sensei config --model mistral/mistral-small-latest
```

For another [LiteLLM-supported provider](https://docs.litellm.ai/docs/providers), export its API-key variable and set its `provider/model` ID. The examples use Bash/Zsh syntax; in PowerShell, use `$env:PROVIDER_API_KEY = 'YOUR_KEY_HERE'` instead.

### 3. Check your setup and start

```bash
sensei doctor
sensei
```

Type `exit` to leave. Use `sensei config --show` to check your selected model.

## How commands are handled

| Verdict | Interactive | One-shot |
| --- | --- | --- |
| `safe` | Choose Copy, Run, or Skip. | Runs automatically. |
| `caution` | Copy or Run requires confirmation. | Asks for confirmation. |
| `blocked` | Command withheld. | Refuses execution. |

Review commands before approving them. If a task needs a second read-only command, Sensei can present it for a separate Copy or Run choice. Interactive mode withholds sensitive or credential-bearing commands. See the [safety rules](docs/safety-gate.md) and [what is sent to the model](docs/architecture.md#what-is-sent-to-the-model).

## Saved recipes

Save, list, and preview named shell commands locally without executing them or calling a model.

```bash
sensei recipes save git-status "git status -s" --file ./recipes.toml
sensei recipes list --file ./recipes.toml
sensei recipes preview git-status --file ./recipes.toml
```

## Develop from source

```bash
git clone https://github.com/getdownandcode/shell-sensei.git
cd shell-sensei
uv sync
uv run sensei
```

[Contributing](CONTRIBUTING.md) · [Security](SECURITY.md) · [MIT license](LICENSE)
