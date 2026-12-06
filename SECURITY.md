# Security Policy

## Reporting a Vulnerability

Please **do not** report security vulnerabilities through public GitHub issues.

If you discover a safety-gate bypass, command-injection vector, or credential leak in `shell-sensei`, please report it privately via GitHub Security Advisories (`Security` -> `Advisories` -> `Report a vulnerability`) on:

https://github.com/getdownandcode/shell-sensei/security/advisories

Please include:
- The input prompt or command string
- Your OS and shell
- Expected vs. actual `safety.classify` verdict or execution behavior

We will acknowledge receipt promptly and ship a fix with regression tests before public disclosure.
