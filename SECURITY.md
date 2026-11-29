# Security Policy

## Supported versions

Only the current head of the `remi` branch receives security fixes. Reproduce on it before reporting.

## Reporting a vulnerability

Do not open a public issue with exploit details. Use GitHub's private reporting: **Security → Report a vulnerability** in [this repository](https://github.com/beautifulrem/forge-neo-remi/security). If that option is unavailable, open an [issue](https://github.com/beautifulrem/forge-neo-remi/issues) that only asks for a private contact.

Include the commit hash, launch flags (`--listen`, `--auth`, `--api`, TLS or proxy setup), the affected route or page, and the steps to reproduce.

Issues in upstream Forge Neo code that Remi ships are fixed here; please do not report Remi's behavior to upstream projects.

## Scope and hardening

The threat model, the controls in place, how to run Remi on a network (`--listen`, `--auth`, TLS, reverse proxies) and known residual risks are documented in [docs/remi-webui/security.md](docs/remi-webui/security.md).
