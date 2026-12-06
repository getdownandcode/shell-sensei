# Safety Gate

`classify(command: str, ctx: Context) -> Verdict` in `src/shell_sensei/safety.py` is a pure function with zero I/O and no LLM calls.

## Classification Flow

1. Reject empty or whitespace-only commands (`caution` — nothing to run).
2. Scan the raw command string (respecting quotes) for high-risk shell constructs:
   - Unquoted redirection (`>`, `>>`) or command substitution (`$(...)`, backticks) -> at least `caution`.
   - Fork bomb patterns -> `blocked`.
3. Split into pipeline/chain segments on `|`, `&&`, `||`, `;`, and newlines (respecting quotes).
4. Parse each segment with `shlex` (`posix=False` for `powershell`/`cmd`). Malformed quoting returns `caution`.
5. Classify every segment against the rule tables at the top of `safety.py`. The overall verdict is the worst segment (`blocked` > `caution` > `safe`), including cross-segment checks (such as `curl`/`wget` piped to `sh`/`bash`/`python`).
6. In the CLI, if the LLM marked `reads_only=False` while `safety.py` returned `safe`, escalate to `caution`. The gate never downgrades.

## Risk Levels

- **`blocked`** — Refused unconditionally (exit code `2`), never overridden by `--yes`:
  - Destructive `rm` (`-r`/`-f`) targeting `/`, `~`, `$HOME`, `*`, or system directories (`/etc`, `/usr`, `/bin`, `/sbin`, `/lib`, `/var`, `/boot`)
  - Raw disk/filesystem tools (`dd` with `of=/dev/...`, `mkfs*`, `fdisk`, `parted`, `wipefs`)
  - Recursive `chmod`/`chown` on `/`
  - Remote code execution pipes (`curl`/`wget` into `sh`, `bash`, `python`)
  - Host power state commands (`shutdown`, `reboot`, `halt`, `poweroff`)
  - Windows drive-root destruction (`Format-Volume`, `diskpart`, `Remove-Item -Recurse -Force`, `del /s /q`)
- **`caution`** — Requires `y/N` confirmation (skippable only with `--yes`):
  - `sudo`, redirection, command substitution, `eval`, `sh -c`/`bash -c`
  - Mutating commands (`rm`, `mv`, `cp`, `kill`, `pkill`, `chmod`, `chown`, `docker rm/rmi/stop/kill/prune`, `git push/reset/clean/checkout`, package installs/uninstalls, downloads)
  - Any unrecognized command (default-safe policy: unknown means `caution`)
- **`safe`** — Read-only allowlisted commands (`ls`, `pwd`, `cat`, `head`, `tail`, `du`, `df`, `ps`, `lsof`, `ss`, `netstat`, `ip addr`, safe `find` without `-delete`/`-exec`/`-ok`, read-only `git`/`docker` subcommands, tool list/version checks, and Windows read-only equivalents).

## Extending Rules

Keep all allowlists and blocklists in the top-level rule constants of `src/shell_sensei/safety.py`, and add parametrized cases to `tests/test_safety.py` for every rule change.
