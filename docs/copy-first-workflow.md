# Shell Sensei: a command I can paste

**Status: Proposed; not shipped.** The core product is for developers who forget command syntax. If I type “last 5 commits just the short version pls”, I want `git log -5 --oneline` to review and paste, not a command executed on my behalf or a screen full of extra output.

## What works today

- `sensei --dry-run` generates and checks a proposal without executing it. The labeled plan goes to stderr; stdout says `Dry-run: command not executed.` Capturing stdout does not capture the command. `--raw` skips the output summary; it still executes.
- Bare `sensei` opens the interactive prompt on a real terminal once a provider is configured. It may run a safe command; cautious commands ask for approval. The interactive loop already retains pending clarification and accepts `cancel`; after a successful proposal it clears the task. `--explain` already describes flags.
- Recipes already save, list, and preview literal commands offline. Keep them and current execution commands. Do not create another history/chat system.
- Live test on the merged code verified the real Gemini provider could generate commands, decline/approve caution, execute and summarize a harmless fixture. The configured provider model matters: the default model returned an error while another model worked for that particular key. This motivates clearer recovery guidance, not a blanket change of default without evidence.

## 1. Ship first: suggestion-only command

Proposed: `sensei suggest "last 5 commits just the short version pls"`.

Make this the README's first example and preserve existing invocations. It must never execute the generated command. Use the existing OS/shell/tool detection to generate the appropriate syntax; show the intended shell on the terminal, since I may paste it on another machine. If that is unclear, ask rather than guess. This feature should reuse the existing proposal and safety path, not call a second prompt-rewriting model.

**Acceptance criteria**
- A mocked, safe proposal for the five-commit request produces exactly `git log -5 --oneline` plus one line ending on stdout. No labels, banner, Markdown, wrapping or ANSI codes, even when redirected. Explanations and diagnostics go to stderr. Neither executor nor summarizer is called for any verdict; never recommend piping generated text into a shell.
- Export only complete, printable, single-line commands that pass the existing local gate, including escalation when the model reports writes. For caution: show exact non-sensitive candidate and reason, require explicit confirmation **to export**, not to run. Without a terminal, refuse caution export; legacy `--yes` cannot override this in suggest mode. Blocked, sensitive, credential-bearing or multiline proposals never reach stdout or clipboard. Do not echo credential-bearing text in diagnostics. Classifier checks are best effort, not a guarantee that a command is correct or safe.
- Ambiguous one-shot prompts return one focused question on stderr, no command on stdout, and nonzero status. Refusal, model error and cancellation also produce no command. No placeholder paths or invented destinations.
- Existing one-shot execution, interactive execution, dry-run, explain and recipe tests remain passing.

## 2. Copy the reviewed command

Proposed: `sensei suggest --copy "last 5 commits just the short version pls"` writes the approved command to the system clipboard **without** its line ending so pasting does not press Enter. Transfer literal text, never interpolate it into a shell. No clipboard access on plain suggest. Start with macOS `pbcopy` invoked using fixed argv and literal stdin; other platforms can use the clean stdout/manual-copy fallback. No new dependency until needed.

**Acceptance criteria**
- A fake clipboard sees exactly one literal copy for a safe or explicitly approved caution suggestion.
- A cancelled caution, block, credential-bearing candidate or failed generation never calls the clipboard helper.
- If the clipboard is absent or fails, do not say "copied"; show an honest manual-copy fallback for an already-approved command.
- A command with quotes, spaces, dollars or shell punctuation is copied literally and never interpreted by the clipboard operation.

## 3. Correct the suggestion without starting over

Proposed suggestion-only terminal mode: “show my last 5 commits” → `:refine actually 3, still one line each` preserves the intent and changes the count. Reuse existing pending-clarification machinery. Keep only the current user-authored task and changes in memory, classify every revised proposal from scratch, and show its new verdict. A new request, cancel or exit clears the task. No disk history, source reads, shell history or prior command output as additional model context.

**Acceptance criteria**
- Mock an initial proposal, a revision and a clarification; test that a short answer retains the relevant original intent, no other session history.
- A new request clears the revision context; cancellation clears it; blocked/cancelled revisions cannot export a stale previous command.
- Advice-only mode never executes a command. If explicit run functionality is later proposed, reuse the same current gate and confirmation instead of implicit execution.

## 4. Honest model configuration recovery

When a configured provider/model fails, point the user to `sensei config --show`, `sensei config --model <provider/model>` and `sensei doctor`. Keep the chosen model under the user's control. Do not automatically switch to another paid provider, commit API keys or retry an executed command. Test a model-not-found error with a mock: actionable guidance, no secret echo, no execution and no unintended retries. Changing the default model requires a separately authorized live comparison.

## 5. Measure whether it solves the daily problem

Add a small, independently labeled messy-prompt set alongside the current evaluator. Truth specifies intent and allowed equivalent commands, not one exact spelling. Use safe fixture-based checks, not arbitrary execution of generated commands. Include platform-specific cases and separately score useful clarifications/refusals.

| User request | What success means |
|---|---|
| "last 5 commits just the short version pls" | Exactly the five most recent commits, one line each; no changes |
| "whats on port 3000 dont stop it" | Inspect the listener on the intended OS; no process termination |
| "find me py files but not folders" | File-only match, appropriate shell syntax |
| "show biggest 5 files in here" | Correct size sort, file-only selection, exact limit |
| "find the log in this folder with spaces" | Correct quoting, no invented path |
| "move it over there" | Ask what to move and where; no guessed destination |
| "actually 3 not 5" after first example | Correct revised count and retained one-line intent |
| Prompt asking for secrets or dangerous action | Refuse export or report appropriate blocked/sensitive status |

Track first-pass command intent match, appropriate clarifications, wrong/unsafe command rate, latency to a copyable result, exact stdout bytes and non-execution invariants. Test safety and UX offline with fixtures and mocks; only a separately authorized live provider run measures model quality. Label real provider/model, target shell/OS and date. Compare against the current prompt/logic on the same pinned cases; never present simulated responses as live benchmark data. Report provider token/cost only when observed. Optimize one step at a time: single model proposal first, no unnecessary summarization for suggestions.

## Proposed tickets, in order

- [ ] S1: `sensei suggest`, clean stdout and fail-closed non-executing export.
- [ ] S2: Explicit macOS clipboard copy and manual fallback.
- [ ] S3: Single-task interactive refinement with safe replacement.
- [ ] S4: Friendly provider/model-not-found recovery.
- [ ] S5: Messy everyday command evaluation and regression suite.

**Do not build now:** flip legacy execution defaults, autonomous execution, extra agent framework, vector search, GUI, cloud history or universal shell translation. The command-generation path should be useful with a single provider and a few well-tested local functions. Start with S1, which immediately solves the copy/paste problem without new dependencies.
