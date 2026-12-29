# Contributing to Forge Neo Remi

Remi is an independent downstream branch of [Forge Neo](https://github.com/Haoming02/sd-webui-forge-classic/tree/neo). File Remi issues and pull requests in [this repository](https://github.com/beautifulrem/forge-neo-remi) only; do **not** file them against upstream repositories.

## Reporting bugs

Reproduce on the latest release (its `vX.Y.Z` tag from [Releases](https://github.com/beautifulrem/forge-neo-remi/releases/latest)) or the current `remi` branch with third-party extensions disabled, then open an [issue](https://github.com/beautifulrem/forge-neo-remi/issues) with:

- the version line Remi prints at startup and shows on **Settings → Server and models** (`0.0.1 (alpha), stable 1a2b3c4d5`), or the commit hash (`git rev-parse HEAD`)
- OS, GPU, Python and PyTorch versions
- model family, checkpoint and quantization format
- launch flags (`COMMANDLINE_ARGS`)
- the full traceback or console output

Security issues: see [SECURITY.md](SECURITY.md) instead of opening a public issue.

## Pull requests

- **Declare, don't special-case:** describe model behavior through `ModelCapability` and extension UI through `remi.ui` ([extension guide](docs/remi-webui/extension-guide.md), [architecture](docs/remi-webui/architecture.md)). Gradio imports are banned.
- **Shared-origin files:** a fix to a file that came from Forge Neo is registered in `tools/upstream_forks.py` and in [upstream-absorption.md §1](docs/remi-webui/upstream-absorption.md#1-where-upstream-files-went), with a test that pins it. `python tools/upstream_forks.py budget` must pass.
- **Line endings:** files listed in `tools/upstream_crlf.txt` keep CRLF (`python tools/check_line_endings.py`, `--fix` to repair).
- **Localization:** new user-facing strings get `zh_CN` translations (the `i18n:server` / `i18n:spa` steps check parity).
- **Docs:** update the README and usage guide in English and 简体中文 together when user-visible behavior changes.
- **Changelog:** add a user-visible change under `## Unreleased` in [CHANGELOG.md](CHANGELOG.md) (with an **Upgrade notes** entry when users must act). A change to the data in `remi-data/` that an older Remi would misread raises `DATA_GENERATION` with a migration ([releasing.md](docs/remi-webui/releasing.md#data-migrations)).

## Checks

Run the full gate before opening a PR:

```sh
tools/check.sh                         # every step (Python, extensions, contracts, SPA build, Vitest, Playwright)
tools/check.sh --only env,ruff,ty      # fast Gradio-free env, Ruff lint/format, and ty typecheck
tools/check.sh --only ruff,ty,pytest   # a quick subset while iterating
```

Steps, coverage floors and the real-server smoke tests are described in [testing.md](docs/remi-webui/testing.md). CI (`.github/workflows/check.yml`) runs the same steps (including `ruff:format` and `ty`) across three jobs (Python, SPA build/lint/unit, and a 3-shard SPA Playwright E2E matrix) with `--strict` behind a final `Check gate`.

## License

Contributions are accepted under the project's [GNU AGPL-3.0](LICENSE) license.
