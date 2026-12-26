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

18 independent multi-constraint prompts cover incident rollups, filtered Git history, quoted paths, nested file exclusions, file size and permission checks, archives, CSV/TSV/JSON aggregation, checksums, shell parsing, symlinks, sorted intersections, and local-listener inspection. Offline fixture tests cover the fixed references; 17 categories run vetted literal commands in disposable fixtures, with the listener case limited to proposal/classification. Four checked commands exceed 150 characters, including a 347-character aggregation. The 207-character command fits the review/copy workflow at 48 columns without truncation.

The opt-in live sampler separately measures the selected LLM's proposal and explanation quality; unrecognized alternatives require review and never execute automatically.

```bash
uv run python tests/eval/stress_matrix.py --live --diagnose
```

## Gemini and NVIDIA live regression (2026-12-26)

All provider requests used synthetic context and fictional data. No generated commands were automatically executed by proposal samplers.

| Run | Result | Latency |
| --- | --- | --- |
| Gemini 3.5 Flash-Lite, 21 product cases | 16 exact passes, 5 unverified alternatives | 2.03 s median |
| Gemini 3.5 Flash-Lite, 18 stress cases | 17 alternatives requiring review, 1 response-validation failure; 17/17 explanation hygiene passed | 2.74 s median |
| Gemini guarded CLI flows | Package-manager probe and separately reviewed follow-up passed; Git and search were held for literal review | — |
| NVIDIA Nemotron Lightning 30B-A3B, default setting | 4/5 sampled cases passed; one withheld PostgreSQL proposal | 12–123 s observed |
| NVIDIA non-thinking experiment | 1 exact pass, 1 alternative, 2 failures; stopped before stress cases | 1.2–5.7 s observed |

Gemini repeatedly returned a literal tab as the leading awk field separator, failing the printable command invariant. The narrow Bash/Zsh representation fix yielded three printable, safety-classified responses in three targeted live retests; the aggregation programs remained unverified alternatives. Offline fixtures check byte-for-byte argv and actual awk output, including attached and separate `-F` options. Other controls remain rejected.

The follow-up Gemini run made 17 observable product proposals (14 exact passes, 3 review-required variants) before the Mac disconnected; later results were not available. This was not a completed full post-fix run. The final review tightened clarification and tool-availability grading; those later criteria were not applied retroactively to live scores.

The product and stress harnesses deliberately separate exact or proven equivalent commands from unknown variants. A review outcome is not proof of wrong syntax or correctness. No performance or live model accuracy claim is inferred from the offline suite.

## Legacy proposal benchmark

**Status: baseline not yet run.**

On 2026-12-13 no provider API keys were present in the development
environment for this release prep (`GEMINI_API_KEY`/`GOOGLE_API_KEY`,
`OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, and `GROQ_API_KEY` all unset), so the legacy benchmark below has not been run. For actual later live evaluation results, see the separate product and stress sections above.
`tests/eval/run_eval.py` writes its separate dated legacy report (model, provider, accuracy, per-gate-level counts, and average latency) to `docs/eval-legacy-results.md` by default.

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
providers and keep the most recent dated legacy output as the baseline:

```bash
export GEMINI_API_KEY='YOUR_KEY_HERE'
uv run python tests/eval/run_eval.py --model gemini/gemini-3.5-flash-lite

export OPENAI_API_KEY='YOUR_KEY_HERE'
uv run python tests/eval/run_eval.py --model openai/gpt-4o-mini
```

Run it the same way for Anthropic and Groq if keys are available:

```bash
uv run python tests/eval/run_eval.py --model anthropic/claude-haiku-4-5
uv run python tests/eval/run_eval.py --model groq/openai/gpt-oss-120b
```

The harness never executes proposed commands and is never run in CI (it needs
a real API key). Each run regenerates its separate report with the run date, model, and
provider in the header.
