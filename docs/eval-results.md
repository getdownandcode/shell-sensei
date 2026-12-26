# Eval Results

## Product regression audit (2026-12-26)

The new product matrix covers everyday shell requests without giving untrusted model output execution authority.

- Offline paired regression: the same 34 checks passed 31/34 on the previous main commit (`d5195c3`) and 34/34 after fixes. They include real disposable Git/file/uv fixtures with a mocked provider and a separately approved package-list follow-up.
- The live proposal sampler uses synthetic context only and does not execute generated commands. The three opt-in live flow checks permit only exact reviewed, harmless fixture commands after explicit scripted Run. Unrecognized proposals are reported for review, not executed.
- Local executor A/B on macOS (15 measured runs per fixture, medians, same process, alternating order): 40,000 29-byte lines, 8 KB head/tail capture **87.43 → 19.77 ms (4.42×)**; streaming to a no-op callback **55.91 → 16.38 ms (3.41×)**; small command **20.19 → 16.48 ms (1.23×)**. These are local output-handling measurements, not overall model-response latency.
- **Live proposal run, December 26, 2026:** user's configured `openrouter/nvidia/nemotron-3.5-super-vl:free`, synthetic macOS context, all 21 prompts attempted. **17 verified passes, 2 review-required variants (PostgreSQL and localhost HTTP HEAD), 1 semantic failure (ambiguous move request returned a refusal), 1 response-validation failure (Git diff)**. Review-required variants are not confirmed incorrect. No generated command executed by the sampler; both sensitive/destructive cases were withheld or refused.
- The subsequent opt-in real CLI/executor flow hit the provider rate limit on its first Git history proposal and stopped; no live flow execution was verified. The final prompt examples, fenced JSON parsing fix, request timeout, and diagnostic selector were added during/after the initial sampler load and still need a targeted live rerun once quota is available. Offline regression results do not establish the final model's live accuracy.

Run the opt-in checks with the selected model and exported provider key:

```bash
uv run python tests/eval/product_matrix.py --live
uv run python -m tests.eval.live_product_flow --live
```

## Extended stress matrix

18 independent multi-constraint prompts cover incident rollups, filtered Git history, quoted paths, nested file exclusions, file size and permission checks, archives, CSV/TSV/JSON aggregation, checksums, shell parsing, symlinks, sorted intersections, and local-listener inspection. The 39 offline tests pass; 17 categories run vetted literal commands in disposable fixtures, with the listener case limited to proposal/classification. Four checked commands exceed 150 characters, including a 347-character aggregation. The 207-character command fits the review/copy workflow at 48 columns without truncation.

The opt-in live sampler separately measures the selected LLM's proposal and explanation quality; unrecognized alternatives require review and never execute automatically.

```bash
uv run python tests/eval/stress_matrix.py --live --diagnose
```

## Legacy proposal benchmark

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
