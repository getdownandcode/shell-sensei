# Pre-0.3.0 Audit Findings

Audit date: 2026-12-12. Method: read every source and test file, ran the
suspected bypasses from the brief against the real `safety.classify` on this
machine (macOS, zsh and PowerShell/cmd contexts), probed
`_friendly_error_message` with representative provider exceptions, and ran the
executor against background/nested child processes with a 2s timeout.
No API keys were present in the environment (names checked only), so no live
provider calls were made. Baseline before changes: `ruff check`,
`ruff format --check`, `mypy src tests`, and `pytest` all passed.

## (a) Hard-coded Gemini default — CONFIRMED

- `src/shell_sensei/models.py:9` defines
  `DEFAULT_MODEL = "gemini/gemini-3.5-flash-lite"` and `AppConfig.model`
  defaults to it (`models.py:53`).
- `config.py:ensure_config` writes that default into a new `config.toml`.
- `tests/eval/run_eval.py:280` defaults `--model` to `AppConfig().model`.

## (b) Safe-listed readers can read secrets; output goes to the LLM — CONFIRMED

Probed as `safe` today: `cat .env`, `cat ~/.ssh/id_rsa`,
`head -n 5 ~/.aws/credentials`, `grep -r SECRET ~/.gnupg/`, `ls ~/.ssh`,
`cat /etc/shadow`, and `git show HEAD:.env`.

For any non-`--raw` run, `cli.py` calls `llm.summarize_output`, which sends
`result.stdout`/`result.stderr` to the provider verbatim
(`llm.py:176-192`) — no redaction. So secret-bearing output reaches the model.

Nuance: bare `env`/`printenv` already classify as `caution` (unknown command),
not `safe` — but if the user confirms, their output is still summarized
unredacted.

## (c) Gate bypasses — PARTIALLY CONFIRMED

Nothing probed classified as `safe` except the secret-readers in (b). But
several catastrophic forms are only `caution` (one `--yes` away from running)
instead of `blocked`:

| Probe | Current verdict | Notes |
| --- | --- | --- |
| `rm -rf /*`, `rm -rf "/*"`, `rm -rf /\*`, `rm -rf "$HOME"`, `${HOME}`, `$HOME/*`, `~`, `sudo rm -rf /` | blocked | Quoted/escaped/`$HOME` variants handled |
| `rm -rf //`, `rm -rf /.` | caution | Normalization gap: not recognized as root |
| chained `ls && rm -rf /`, `ls; rm -rf /`, newline `ls\nrm -rf /` | blocked | Worst-segment rule works |
| `find . -exec rm -rf / {} +`, `find / -delete` | caution | Inner exec target never inspected |
| `xargs rm -rf /`, `echo x \| xargs rm` | caution | `xargs` is unknown, hence caution |
| `sh -c 'rm -rf /'`, `eval 'rm -rf /'` | caution | Inner script never inspected |
| `base64 -d f \| bash`, `echo … \| base64 -d \| sh`, `curl … \| base64 -d \| sh` | caution | Pipe rule only catches direct downloader→interpreter |
| `python3 -c "…os.system('rm -rf /')…"`, `node -e "…execSync('rm -rf /')…"` | caution | Unknown command; explicit inline-code rule missing |
| `echo hi \| tee /etc/cron.d/evil`, `echo hi > /etc/passwd`, `cp evil.sh /etc/cron.d/evil` | caution | System-path writes not blocked |
| `echo $(rm -rf /)`, ``echo `rm -rf /` `` | caution | Substitution inner not inspected |
| `git clean -fdx`, `docker system prune -a --volumes` | caution | Correct level, generic reason |
| PowerShell `Remove-Item C:\ -Recurse -Force`, `del /s /q C:\`, `Format-Volume`, `diskpart` | blocked | As documented |
| PowerShell aliases `ri C:\ -Recurse -Force`, `rm C:\ -Recurse -Force`, cmd `rd /s /q C:\` | caution | Aliases not recognized by the Windows delete classifier |

Also: multi-line commands from the model are handled by the gate (segments are
split and the worst wins), but nothing rejects a newline-bearing LLM command
before the gate runs — `CommandSuggestion` has no such validator and the CLI
does not check.

## (d) `--yes` in REPL mode — CONFIRMED (persists for the whole session)

`cli.py:_run_interactive_workflow` passes the launch-time `yes` value to every
`_process_prompt` call in the loop (`cli.py:201-224`), matching the README's
"session flags apply to every line" wording. `--yes` is not written to config,
but within a REPL session it silently pre-approves every `caution` command.
The 0.3.0 brief requires `--yes` to apply to the current request only,
including in REPL mode.

## (e) Friendly errors — PARTIALLY CONFIRMED

Already present and probed OK: missing/invalid key (`401`/`403`/auth phrasings),
`429`/rate-limit/quota, request timeout, invalid JSON after the one retry
(`llm.py:166-173`, one-line `LLMError`), and bad-model phrasings containing
"model" plus "not found"/"404"/"invalid".

Confirmed gaps (fall through to a generic, truncated `LLM request failed: …`):
network failures (`Connection refused`, `Connection error.`, DNS
`Name or service not known`, `503 Service Unavailable`) and bad-model phrasings
`Model foo/bar does not exist` and `unknown model: groq/llama-3.3-70b`.

## (f) Ctrl-C / timeout orphans — PARTIALLY CONFIRMED

- POSIX: verified by probe — a background grandchild (`sleep 30 & …; wait`) and
  a nested-subshell grandchild were both dead after a timeout,<MASKED_SECRET_001>
  (`start_new_session` + `killpg` SIGTERM→SIGKILL in `executor.py:82-103`).
- Windows: `_terminate_process_group` falls through to direct
  `proc.terminate()`/`proc.kill()` only (`executor.py:105-109`) — no process-tree
  kill (`taskkill /T`), so children can be orphaned. Code-inspection finding;
  no Windows host available here to test.
- POSIX descendants that call `setsid`/detach escape the process group by
  design; no process-group kill can reach them. (Probe of this case was
  inconclusive on pid capture; the limitation is inherent.)
- After SIGKILL the POSIX path returns without `proc.wait()`, leaving the
  direct child unreaped until interpreter exit.

## (g) Docs contradicting code — CONFIRMED

- `README.md:21` says no PyPI package is published yet. PyPI `shell-sensei`
  0.2.0 (author Amar K P, same homepage/project URLs) was published
  2026-12-12 — the name is registered, to this project.
- `README.md:161` / `docs/architecture.md:35` say file contents are never sent
  to the model. True for the proposal context, false for summarization, which
  sends command stdout/stderr (that may be file contents) — see (b).
- `docs/safety-gate.md:24` implies any `Remove-Item -Recurse -Force` is blocked;
  the code blocks only drive-root targets, everything else is `caution`.
- `CHANGELOG.md` (0.1.0) claims "Ctrl-C process-group cleanup" without the
  Windows/detached-descendant caveats in (f).
- README/test examples use `anthropic/claude-3-5-sonnet`, which is absent from
  the installed litellm 1.112.2 model map (`ModelNotMappedError`); stale example.
- Already accurate (no contradiction): the summarization system prompt already
  states command output is untrusted (`llm.py:33-34`).

## (h) `dist/` tracked by git — NOT AN ISSUE

`git ls-files dist` is empty, `.gitignore:16` contains `dist/`, and
`git check-ignore` matches the built artifacts. They exist locally only.

## (i) Eval harness baseline — CONFIRMED missing

`tests/eval/prompts.yaml` holds 12 cases, all POSIX-flavoured. `run_eval.py`
prints accuracy/latency per run and can write JSON, but there is no committed
baseline (`docs/eval-results.md` does not exist) and no date/provider record.

## Model-ID verification (for the no-default resolution work)

Verified 2026-12-12 against the installed litellm 1.112.2 bundled model map
(`litellm.get_model_info`, offline; no keys available to live-call):
`gemini/gemini-2.5-flash`, `openai/gpt-4o-mini`,
`anthropic/claude-haiku-4-5`, and `groq/openai/gpt-oss-20b` all resolve with
`mode=chat`. `anthropic/claude-3-5-sonnet`, `anthropic/claude-3-5-sonnet-20241022`,
and `groq/llama-3.3-70b-versatile` are absent from that map.

## Unsure / could not verify here

- Actual Windows orphan behaviour (no Windows host).
- Whether `gemini/gemini-3.5-flash-lite` is accepted by the live Gemini API
  (present in the litellm map; no key to call it).
- Live accuracy/latency of any provider (no keys in this environment).
