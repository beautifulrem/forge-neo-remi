# Releasing Remi

How Remi is versioned, which channels users follow, and how a release or a Nightly is published. Users' side (switching channel, rolling back): [usage.md, Updating and Rolling Back](usage.md#updating-and-rolling-back).

## Versions

- `REMI_VERSION` in [`remi/ui/version.py`](../../remi/ui/version.py) is the single source: a plain `X.Y.Z`. Extensions compare their `min_remi_version` with it, so raise the minor version with a change an extension may rely on and the patch version for fixes.
- `REMI_RELEASE_STAGE` is the series' stage, shown after the version: `0.0.1 (alpha)`. Formal releases are currently the **alpha** series, starting at 0.0.1. The stage is a label, not a SemVer prerelease: an alpha release is still a formal release (GitHub's latest release), and `min_remi_version: "0.0.1"` holds on `0.0.1 (alpha)`. Later series change the stage (`beta`, then `""`).
- Tags: `vX.Y.Z` for releases, `vX.Y.Z-nightly.N` for Nightlies. The repository also carries Forge's own tags (`2.28.1`, `1.14`, `pre`): every Remi tool matches `v*` only.
- The Forge Neo base (`modules_forge/forge_version.py`, `neo 2.33`) follows upstream syncs and is shown next to Remi's version.
- `remi/release.py` works out the running build: `stable` on a release tag, `nightly` on a Nightly tag, `dev` on any other commit, `unknown` without `.git`. It is printed at startup (`Version: Remi 0.0.1 (alpha), dev 391521d04 - Forge neo 2.33`), shown on **Settings → Server and models**, and returned by `GET /api/v2/server/status` (`version`, `release`).

## Channels

| Channel | Where | Published by |
| --- | --- | --- |
| Stable | release tag `vX.Y.Z` (GitHub's latest release) | A maintainer runs `.github/workflows/release.yml` with an existing tag; all jobs of `check.yml` and `windows.yml` must pass |
| Nightly | prerelease tag `vX.Y.Z-nightly.N` | `.github/workflows/nightly.yml`, when push checks pass on the `remi` tip; replaces the previous Nightly |
| Development | `remi` branch | every merge |

A Nightly's version is the release it leads to: `REMI_VERSION` while that version is unreleased, else the next patch (after `v0.0.1`: `0.0.2-nightly.N`), and `N` counts the commits since the last release (the release commit itself gets `vX.Y.Z-nightly.0`). Several commits pushed at once get one Nightly, for the tip `check.yml` ran on — a run that finds itself behind the tip skips, so the last published Nightly stays while checks run or fail. To avoid publishing two Nightlies at once, the workflow prepares the replacement as a draft, deletes older Nightly releases and tags, then publishes the draft. If the last step fails, rerun the workflow to publish the draft. Nightlies are never marked as the latest release, so `GET /repos/.../releases/latest` and the README badge always name the formal release.

If a Nightly was missed (a cancelled run, a fixed failure), a maintainer republishes it from **Actions → nightly → Run workflow** on `remi`: it works only for a commit that already has a successful `check.yml` push run.

## Cutting a release

1. **Changelog.** User-visible changes collect under `## Unreleased` in [CHANGELOG.md](../../CHANGELOG.md) as they land. Fill gaps from the commits since the last release:

   ```bash
   python3 tools/release.py draft
   ```

   Keep the sections Added / Changed / Fixed / Removed, and an **Upgrade notes** section for anything a user must do (a changed launch option, a data migration, a model to download again).

2. **Version.** Move `Unreleased` under the new version and set `REMI_VERSION` (and `--stage` when the series changes):

   ```bash
   python3 tools/release.py prepare 0.0.2
   python3 tools/release.py check
   tools/check.sh
   ```

3. **Tag and push** the release commit and its annotated tag together:

   ```bash
   git commit -am "release: 0.0.2"
   git tag -a v0.0.2 -m "Remi 0.0.2 (alpha)"
   git push origin remi v0.0.2
   ```

4. **Publish by hand**: run the `release` workflow on `remi` with the tag — `gh workflow run release.yml --ref remi -f tag=v0.0.2`, or **Actions → release → Run workflow**. It checks that the tag matches `REMI_VERSION`, that CHANGELOG.md has a non-empty section for it with the same stage, and that the commit is on `remi`; runs every job of `check.yml` (path filters off) and `windows.yml` on it; then creates the GitHub release (title `Remi 0.0.2 (alpha)`, notes from `tools/release.py notes`: the section, install, update and rollback instructions, the compare link) as the latest release. A failed run is run again the same way: it edits an existing release instead of creating another.

`python3 tools/release.py notes --version 0.0.2 --ref <tagged commit>` and `title` print what the workflow will publish.

### Repository settings

- **Settings → Actions → General → Workflow permissions**: the workflows ask for `contents: write` in the publishing jobs only; that needs "Read and write permissions" to be allowed for `GITHUB_TOKEN`.
- Protect the `v*` tags from deletion except by maintainers and Actions (Nightly pruning deletes `v*-nightly.*` tags).

## Data migrations

[`remi/data_version.py`](../../remi/data_version.py) stamps `remi-data/` (`remi-version.json`: version/build, channel, data generation, commit). On startup, before any store opens:

- a different version or channel than the stamp (update, channel switch, rollback) → snapshot `jobs.db`, `files.db`, `recipes.db`, `prompt-tools.db` (sqlite backup API: consistent under WAL) and `config.json` into `remi-data/backups/`, keep the newest three;
- an older data generation → run each migration in `MIGRATIONS` up to `DATA_GENERATION`, then stamp;
- a newer data generation → refuse to start, naming the snapshot command (`REMI_ALLOW_NEWER_DATA=1` overrides).

The stores keep adding their own columns as they open (`JobStore._migrate`), and an older Remi ignores a column it does not know: such a change needs no new generation. Raise `DATA_GENERATION` and register a migration only for a change an older Remi would misread or break on (a renamed or removed column, a moved file, a changed JSON shape in a column, a different meaning of a setting):

```python
def _to_3(root: Path) -> None: ...  # must be safe to run twice: an interrupted start runs it again


DATA_GENERATION = 3
MIGRATIONS = {2: _to_2, 3: _to_3}
```

(The committed example: generation 2 routes `mlx_model` jobs correctly and adds the stage-cache identity column to a jobs.db a generation-1 store created without it.)

Mention it under **Upgrade notes** in the changelog: users who roll back past it must restore the snapshot (the older Remi refuses the newer data).

## A bad release

There is no release branch to hold back or move: what points users at a release is the tag and which release GitHub calls the latest. Do not demote the bad release to a prerelease — the only prerelease is the current Nightly. Instead:

1. Point users away from it at once: mark the previous release as the latest again, and say why in the bad release's notes.

   ```bash
   gh release edit v0.0.2 --notes-file notes-with-warning.md
   gh release edit v0.0.1 --latest
   ```

2. Fix it on `remi` (a revert is fine) and publish the next patch release (`0.0.3`) the usual way; it becomes the latest release.
3. If a user's data was migrated by the bad release, the changelog's **Upgrade notes** tell them which snapshot to restore.

Nightlies need none of this: the next tip to pass its push checks replaces the current one.

## Tests

`tests/test_remi_release.py` covers `tools/release.py` (version and changelog checks, `prepare`, notes, Nightly versions and pruning), `remi/release.py` (channel detection) and `remi/data_version.py` (stamps, snapshots under WAL, migrations, the newer-data refusal, restore), and checks that the committed CHANGELOG.md and `REMI_VERSION` agree.
