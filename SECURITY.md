# Security policy

## Supported versions

This is a portfolio and training project with no releases. Only the latest
commit on `main` is maintained; fixes land there and nowhere else.

## Reporting a vulnerability

Please do **not** open a public issue for a security problem.

Use GitHub's private reporting instead: the **Security** tab of this repository,
then **Report a vulnerability**. If that button is not available, open an issue
titled "Security contact" with no details, and a private channel will be
arranged.

Include what you found, how to reproduce it, and what an attacker gains. You can
expect a first answer within seven days; a confirmed issue is fixed on `main`
and credited in the fix unless you prefer otherwise.

## Secrets

Every key and token is read from a local `.env` that git ignores; `.env.example`
lists the names with empty values. If you find a credential in
this repository's history, report it the same way. It will be revoked, since
deleting it from the files would not be enough.

## What is in scope here

- An approval without the token. Saving a report pauses the agent until a human
  approves, and `RR_APPROVE_TOKEN` protects the approval endpoint.
- An agent run that escapes its step or token budget.
- A tool call outside the declared schema.
- Prompt injection through retrieved documents.

Long evaluation runs and unattended coding agents run in a Docker sandbox;
the rules they follow are in [docs/agent_sandboxing.md](docs/agent_sandboxing.md).
