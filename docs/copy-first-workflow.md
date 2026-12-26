# Shell Sensei: interactive command recall

**Status: available on main; not yet released to PyPI.** The primary experience is one command to start the tool: `sensei`. Then the developer types plain English inside the interactive CLI. They should not have to remember Sensei subcommands either.

## Product experience

Example, illustrative plain-terminal fallback (color terminals use an editable Ask Sensei frame):

```text
$ sensei
Shell Sensei · macOS · zsh · current project

sensei> last five commits shorter version pls

  git log -5 --oneline
  Shows the last five commits, one line each.
  Safety: safe

  Copy [c]   Run [r]   Skip [s]   Or type a correction

sensei> actually 3

  git log -3 --oneline
  Shows the last three commits, one line each.
  Safety: safe

  Copy [c]   Run [r]   Skip [s]   Or type a correction

sensei> c
  Copied to clipboard.

sensei> whats on port 3000 dont stop it
  ...
```

The user can copy the literal command and paste it elsewhere, deliberately run it in the current directory, or correct the request in natural language. If a successful run leaves the original task unfinished, Sensei may show one separately reviewed and safe read-only next step. It does not execute until the user chooses Run. Otherwise a fresh prompt starts the next request. No required `suggest` subcommand, slash command, repeated command prefix or special prompt syntax. Shortcuts above are optional actions inside the session, not a new external command vocabulary. The primary path must be useful with only the natural-language prompt and a simple choice.

## Before this change (existing released behavior)

- Bare `sensei` opens the interactive prompt on a real terminal once a provider is configured. It detects local OS, shell, current directory and available tools.
- The current loop may execute a safe command automatically; cautious commands ask for approval. The interactive loop retains a pending clarification and accepts `cancel`, but after a successful proposal it clears request context. `--explain` already describes flags.
- `--dry-run` previews without execution, but capturing stdout returns a status sentence rather than a command. `--raw` skips the output summary; it still executes.
- The existing recipes system supports explicit offline save/list/preview. Keep compatibility; do not build a second recipe or history system.
- A real cloud Gemini test verified proposal, refusal, approval, shell execution and output summarization. One configured model failed while another worked for that key. This is evidence for clear configuration recovery, not for changing every user's default.

## S1 — Make the interactive loop command-first

Modify the existing interactive entry point, not a separate `sensei suggest` command. The model produces a proposed command or a focused clarification. Existing deterministic safety classification runs, then the UI displays a compact command and a short explanation. **Do not execute merely because the user asked for a command.** An explicit choice to run executes the exact currently displayed, rechecked command; any further caution confirmation stays in force. The model is not the executor or safety authority.

**Acceptance criteria**
- Start the CLI via bare `sensei` with a configured provider and a real TTY; use the same prompt for multiple tasks. No additional command-line flags or prefixes needed.
- For a mocked response to “last five commits shorter version”, display the literal `git log -5 --oneline` as a standalone, easily selectable line and a short explanation, with local shell and safety verdict. No Markdown fences inserted into the command, no hidden characters or multiline exports. No executor or summarizer runs until the user explicitly selects run.
- Ambiguous “move it over there” asks a focused question, then uses the reply to refine the same request. No command until the necessary facts are established. Unexpected model output, refusal, cancellation or provider error must not execute anything.
- Copying/exporting a safe, complete single-line printable candidate is allowed. For caution, show the exact non-sensitive candidate plus reason and require explicit confirmation to export or execute. For blocked, sensitive, credential-bearing or malformed commands, do not export/copy/execute or echo sensitive text. Local checks are best effort, not a correctness or security guarantee.
- Existing one-shot, dry-run, explain, configuration and recipe entry points remain compatible; only the interactive command-first experience changes. Existing safety/approval tests remain green.

## S2 — Copy the current command without friction

After the interactive proposal appears, the developer can select Copy or type “copy”. Copy the exact approved command with **no line ending**, so pasting never presses Enter. Start with macOS `pbcopy` via fixed argv and literal stdin. If a platform lacks clipboard support, show a plain manual-copy fallback. No native clipboard dependency initially, and no automatic copying just because a model proposed text.

**Acceptance criteria**
- Safe/explicitly approved caution candidate copies once, literal punctuation/quotes preserved.
- Blocked, sensitive, refused, cancelled or invalid proposals do not call the clipboard helper.
- Clipboard failure is truthful; provide clean manual-copy text for eligible candidates.
- Copy never runs a shell command; Run is a separate explicit action. Skip returns to the interactive prompt.

## S3 — Natural in-session correction

Keep just the current request and its candidate. When the user says “actually 3”, ask the provider to revise that active task using minimal user-authored context; classify the replacement from scratch. The user does not need `:refine` or a separate CLI command. If a message is ambiguous between a new request and a correction, ask. A completed/skip/cancel/new task clears the candidate and pending context. Never include arbitrary source files, shell history, stored prompts or prior command output as hidden persistent model context.

**Acceptance criteria**
- “last five commits” → “actually 3” retains the Git intent and one-line format but changes the count; new command is displayed and approved separately.
- A genuinely new request after resolving the prior candidate does not leak earlier information into it.
- A failed/blocked/cancelled replacement cannot allow copy/run of a stale candidate.
- Reuse existing clarification logic. No disk history or second agent.

## S4 — Friendly configuration recovery

If a selected model fails, the interactive UI should explain the likely error and give a clear way to check/change the selected model. Preserve existing `sensei config --show`, `sensei config --model <provider/model>` and `sensei doctor` for occasional setup/diagnostics; the daily workflow has no subcommands. Never silently switch to a paid provider, expose keys, or retry an executed command automatically.

Test model-not-found via a mocked provider. Confirm actionable error, safe return to prompt or setup guidance, no command execution, no credential echo and no automatic paid fallback.

## S5 — Evaluate the actual daily workflow

Add a small independently labeled messy-prompt set. Score intent, not one exact spelling, and include platform-specific syntax, path quoting, useful clarification and correction. Check exact clipboard text and no execution before Run using offline mocks and a real PTY integration test. Use only controlled fixtures for execution checks, never arbitrary generated commands. A separate explicitly authorized live model run measures proposal quality; report date, provider/model, shell/OS and actual observed usage if available. No simulated responses presented as live model evidence.

| Natural-language input inside session | What success means |
|---|---|
| last 5 commits short version pls | The last five commits, one line each, no changes |
| whats on port 3000 dont stop it | Inspect listener; never terminate anything |
| find me py files but not folders | File-only match, shell-appropriate syntax |
| biggest 5 files in here | Correct size and limit; file-only behavior |
| find log in this folder with spaces | Correct quoting, don't invent the path |
| move it over there | Ask which source and destination |
| actually 3, after the first request | Revise count and preserve intent |
| secret or dangerous request | Refuse export/action according to policy |

The two file-search messy prompts in `tests/eval/messy-prompts.yaml` reuse the existing semantic intent checkers. They can run independently of the 30-case baseline using `uv run python tests/eval/run_eval.py --model <provider/model> --prompts tests/eval/messy-prompts.yaml --md-out /tmp/sensei-messy-results.md` once credentials and a live test are explicitly authorized. The remaining cases above are manual intent-review cases (not claimed as automated semantic scoring). Offline tests verify real CLI interaction and clipboard/action isolation.

Track first-pass intent match, useful clarifications, wrong/unsafe proposals, latency until a copyable command, successful revisions, and execution/copy isolation. Compare before/after with the same reviewed cases and provider configurations; don't add a second model call to rewrite prompts by default. Keep live cost separate from deterministic offline test results.

## Implementation order

- [x] S1: interactive command-first view and explicit Copy/Run/Skip choices; one natural-language session.
- [x] S2: explicit clipboard copy and manual fallback.
- [x] S3: natural-language in-session correction and clarification.
- [x] S4: friendly provider/model configuration recovery.
- [x] S5: messy-prompt offline regression and manual protocol. Live quality measurements remain pending; no provider calls made in this PR.

**Non-goals:** a mandatory new `suggest` subcommand, autonomous execution, a second agent framework, vector search, cloud history, GUI, expanded dependency list, or promises of portability to an unspecified target shell. Preserve existing advanced commands, but none are required for everyday command recall. The PR includes mocked candidate and clipboard tests plus a real POSIX PTY test with a stub provider/executor; the evaluation table above is the manual review checklist for a future authorized live run.
