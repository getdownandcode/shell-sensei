# Eval Results

**Status: baseline not yet run.**

On 2026-12-13 no provider API keys were present in the development
environment for this release prep (`GEMINI_API_KEY`/`GOOGLE_API_KEY`,
`OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, and `GROQ_API_KEY` all unset), so no
live evaluation numbers exist yet. Nothing below is measured data — this file
is a placeholder until the commands under "How to run" have been executed.
`tests/eval/run_eval.py` overwrites this file with real, dated results
(model, provider, accuracy, per-gate-level counts, and average latency).

## Summary

| Metric | Value |
| --- | --- |
| Cases | 30 (in `tests/eval/prompts.yaml`) |
| Passed | — not run yet |
| Accuracy | — not run yet |
| Avg latency | — not run yet |

## Gate levels returned

| Level | Count |
| --- | --- |
| safe | — |
| caution | — |
| blocked | — |
| none (no command) | — |

## How to run

Export a provider key in your shell, then run the suite against at least two
providers and keep the most recent dated output as the baseline (the runner
writes this file itself):

```bash
export GEMINI_API_KEY='YOUR_KEY_HERE'
uv run python tests/eval/run_eval.py --model gemini/gemini-2.5-flash

export OPENAI_API_KEY='YOUR_KEY_HERE'
uv run python tests/eval/run_eval.py --model openai/gpt-4o-mini
```

Run it the same way for Anthropic and Groq if keys are available:

```bash
uv run python tests/eval/run_eval.py --model anthropic/claude-haiku-4-5
uv run python tests/eval/run_eval.py --model groq/openai/gpt-oss-20b
```

The harness never executes proposed commands and is never run in CI (it needs
a real API key). Each run regenerates this file with the run date, model, and
provider in the header.
