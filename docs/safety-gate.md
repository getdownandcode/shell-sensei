# Safety Gate

`classify(command: str, ctx: Context) -> Verdict` in `src/shell_sensei/safety.py` is a pure function with zero I/O and no LLM calls. `Verdict` carries `level` (`safe`/`caution`/`blocked`), `reasons`, and `touches_sensitive_data`.

The gate is a **best-effort static guardrail, not a sandbox**: it classifies the proposed command string. Dynamic features (variable indirection, code inside interpreters/scripts) can hide intent from string analysis; such forms are `caution` at best. Users remain responsible for what they confirm.

## Classification flow

1. Empty/whitespace-only → `caution`. (The CLI and `CommandSuggestion` validator additionally reject multi-line LLM commands before the gate; the gate itself still splits on newlines as defense in depth.)
2. **Sensitive-path scan** (`touches_sensitive_data`): commands touching `.env*`, `.ssh/`, `.aws/`, `.gnupg/`, `.git-credentials`, `.netrc`, `id_rsa*`/`id_ed25519*`/`id_ecdsa*`/`id_dsa*`, `/etc/shadow`, credential/token files, browser profile dirs (Chrome/Chromium/Firefox/Mozilla/Edge/Safari), keychains, `~/.kube/config`, `~/.docker/config.json`, or bare `env`/`printenv` are at least `caution` — even for allowlisted readers — and the CLI forces raw mode so their output is never sent to the LLM.
3. Scan the raw string (respecting quotes) for high-risk constructs:
   - Unquoted redirection (`>`, `>>`, `&>`) or command substitution (`$(...)`, backticks) → at least `caution`. Substitution contents are classified recursively: a `blocked` inner command blocks the whole.
   - Fork-bomb patterns → `blocked`.
   - Redirection to a system path (`/etc/…`, `/dev/…` except the harmless `/dev/null` sink, `C:\Windows\…`, drive roots, …) → `blocked`.
4. Split into pipeline/chain segments on `|`, `&&`, `||`, `;`, `&`, and newlines (respecting quotes). Parse each with `shlex` (`posix=False` for powershell/cmd); unparseable/unclosed-quote → `caution`.
5. Classify every segment against the rule tables (plain data at the top of `safety.py`). Overall verdict is the worst segment (`blocked` > `caution` > `safe`), with special handling:
   - `sudo` is unwrapped so `sudo rm -rf /` is still `blocked`.
   - `rm` root/home/system targets are normalized first (`//`, `/./`, `/*/`, `$HOME/.`, quoted/escaped forms all count as root).
   - Inner commands are inspected for `sh -c`/`eval`, `find -exec/-ok`, `xargs <cmd>`, and PowerShell `-Command`/`-EncodedCommand`: a `blocked` inner command blocks the whole.
   - Inline code (`python -c`, `node -e`, `ruby -e`, `perl -e`, PowerShell `-Command`) is at least `caution`.
   - Pipes are tracked transitively within a pipeline: downloader (`curl`/`wget`) **or decoder** (`base64`/`xxd`/`openssl`/…) flowing into an interpreter (`sh`, `bash`, `python`, `node`, `powershell`, …) → `blocked`, even through intermediate stages like `tee`.
   - `tee`, `cp`, and `mv` writing to system paths → `blocked`.
   - Windows aliases are first-class: `ri`/`rm` behave as `Remove-Item`, `rd`/`rmdir` as `del`, in powershell/cmd contexts.
6. In the CLI: if the LLM set `reads_only=False` while the gate said `safe`, escalate to `caution`. The gate never downgrades. Sensitive verdicts force raw output handling.

## Risk levels

- **`blocked`** — refused unconditionally (exit 2), never overridden by `--yes`:
  - Destructive `rm -r/-f` on `/`, `/*`, `~`, `$HOME`, `.`/`..`, wildcards at root, or system dirs/prefixes (`/etc`, `/usr`, `/bin`, `/sbin`, `/lib`, `/var`, `/boot`, `/dev`, …)
  - Raw disk tools: `dd of=/dev/…`, `mkfs*`, `fdisk`, `parted`, `wipefs`, `diskpart`, `Format-Volume`
  - Recursive `chmod`/`chown` on `/`
  - Remote/encoded script execution: downloader-or-decoder piped into an interpreter; blocked inner commands via `sh -c`/`eval`/substitution/`find -exec`/`xargs`/PowerShell inline or encoded forms
  - Writes to system paths via redirection (`> /dev/null` is allowed as caution), `tee`, `cp`, `mv`
  - Power commands (`shutdown`, `reboot`, `halt`, `poweroff`)
  - Windows drive-root destruction: `Remove-Item`/`ri`/`rm` with `-Recurse -Force` on a drive root, `del`/`rd`/`rmdir /s /q` on a drive root
- **`caution`** — needs `y/N` confirmation for that one request (`--yes` skips it for that request only, including per-request in the REPL):
  - `sudo`, redirection to ordinary paths, command substitution, `eval`, `sh -c`, inline-code interpreters, encoded PowerShell
  - Mutating commands (`rm`, `mv`, `cp`, `kill`, `pkill`, `chmod`, `chown`, `tee`, `xargs`, `find -delete/-exec`, `docker rm/rmi/stop/kill/prune/system prune`, `git push/reset/clean/checkout/branch -D`, package installs/uninstalls, downloads, `git clean`)
  - Sensitive-path readers and bare `env`/`printenv` (also forced raw)
  - Any unrecognized command (unknown means `caution`)
- **`safe`** — read-only allowlisted commands (`ls`, `pwd`, `cat`, `head`, `tail`, `du`, `df`, `ps`, `lsof`, `ss`, `netstat`, `ip addr`, safe `find` without `-delete`/`-exec`/`-ok`, read-only `git`/`docker` subcommands, tool version checks, Windows read-only equivalents) — unless a sensitive marker is present, which raises them to `caution`.

Execution itself (`executor.py`) streams output, enforces a timeout, truncates head+tail, and on timeout/Ctrl-C terminates the whole process tree (POSIX process group SIGTERM→SIGKILL with reaping; Windows `taskkill /T /F`). Detached (`setsid`/`nohup`) descendants can escape group termination — a known limitation, not a silent guarantee.

## Extending rules

Keep allowlists/blocklists/sensitive markers as the top-level plain-data constants in `safety.py`, and add cases to `tests/test_safety.py` **and** `tests/test_safety_adversarial.py` for every rule change. Never add override flags or bypass paths for `blocked`.
