"""Releases, Nightlies and versioned data (docs/remi-webui/releasing.md).

``tools/release.py`` (the release workflows' logic), ``remi/release.py`` (which build is
running) and ``remi/data_version.py`` (the stamp, snapshots and migrations of ``remi-data/``).
"""

from __future__ import annotations

import contextlib
import importlib.util
import json
import sqlite3
import subprocess
from pathlib import Path

import pytest
import yaml

from remi import data_version, release
from remi.ui import version as ui_version

ROOT = Path(__file__).resolve().parents[1]


def _tool():
    spec = importlib.util.spec_from_file_location("remi_release_tool", ROOT / "tools" / "release.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


tool = _tool()

CHANGELOG = """# Changelog

Intro.

## Unreleased

### Fixed

- a fix

## 0.0.1 (alpha) - 2026-12-01

### Added

- everything
"""


# region tools/release.py


def test_the_committed_version_and_changelog_agree():
    version, stage = tool.read_version()
    assert (version, stage) == (ui_version.REMI_VERSION, ui_version.REMI_RELEASE_STAGE)
    changelog = (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
    assert tool.check(version, stage, changelog) == []
    # once the version has its section (tools/release.py prepare), the section matches it
    if any(title.startswith(f"{version} ") for title, _ in tool.sections(changelog)):
        assert tool.check(version, stage, changelog, tag=f"v{version}") == []


def test_check_reports_each_mismatch():
    assert tool.check("0.0.1", "alpha", CHANGELOG, tag="v0.0.1") == []
    assert tool.check("0.0.1", "alpha", CHANGELOG, tag="v0.0.2") == ["tag v0.0.2 does not match REMI_VERSION 0.0.1 (expected v0.0.1)"]
    assert tool.check("0.0.1-alpha", "alpha", CHANGELOG)[0].startswith("REMI_VERSION '0.0.1-alpha' is not X.Y.Z")
    assert tool.check("0.0.1", "beta", CHANGELOG, tag="v0.0.1") == ["CHANGELOG.md's 0.0.1 section says (alpha), REMI_RELEASE_STAGE is 'beta'"]
    assert "CHANGELOG.md has no section for 0.0.2" in tool.check("0.0.2", "alpha", CHANGELOG, tag="v0.0.2")[0]
    assert tool.check("0.0.1", "alpha", CHANGELOG.replace("## Unreleased\n", "")) == ["CHANGELOG.md's first section must be '## Unreleased'"]
    assert tool.check("0.0.1", "alpha", CHANGELOG + "\n## 0.0.1 - 2026-11-01\n\n- again\n") == ["CHANGELOG.md has two sections for 0.0.1"]
    assert tool.check("0.0.1", "alpha", CHANGELOG + "\n## Old notes\n") == ["CHANGELOG.md heading '## Old notes' is not '## X.Y.Z (stage) - YYYY-MM-DD'"]
    empty = CHANGELOG.replace("### Added\n\n- everything\n", "")
    assert tool.check("0.0.1", "alpha", empty, tag="v0.0.1") == ["CHANGELOG.md's 0.0.1 section is empty"]


def test_prepare_moves_unreleased_under_the_new_version():
    source = 'REMI_VERSION = "0.0.1"\n"""doc"""\n\nREMI_RELEASE_STAGE = "alpha"\n'
    version_text, changelog = tool.prepare(source, CHANGELOG, "0.0.2", "alpha", "2026-12-24")
    assert tool.read_version(version_text) == ("0.0.2", "alpha")
    assert tool.sections(changelog)[:2] == [("Unreleased", ""), ("0.0.2 (alpha) - 2026-12-24", "### Fixed\n\n- a fix")]
    assert tool.check("0.0.2", "alpha", changelog, tag="v0.0.2") == []
    # a new stage, a version that is not newer, nothing to release
    assert tool.read_version(tool.prepare(source, CHANGELOG, "0.1.0", "beta", "2026-12-24")[0]) == ("0.1.0", "beta")
    with pytest.raises(tool.ReleaseError, match=r"not newer than the released 0\.0\.1"):
        tool.prepare(source, CHANGELOG, "0.0.1", "alpha", "2026-12-24")
    with pytest.raises(tool.ReleaseError, match="is empty"):
        tool.prepare(source, changelog, "0.0.3", "alpha", "2026-12-24")
    with pytest.raises(tool.ReleaseError, match=r"is not X\.Y\.Z"):
        tool.prepare(source, CHANGELOG, "v0.0.2", "alpha", "2026-12-24")


def test_release_notes_carry_the_section_and_the_rollback_path():
    stage, date, body = tool.section_for(CHANGELOG, "0.0.1")
    assert (stage, date, body) == ("alpha", "2026-12-01", "### Added\n\n- everything")
    notes = tool.release_notes("0.0.2", "alpha", "- a fix", "v0.0.1")
    assert notes.startswith("Remi's alpha series")
    assert "- a fix" in notes and "python -m remi.data_version" in notes
    assert "git clone --branch v0.0.2" in notes and "git fetch origin --tags && git switch --detach v0.0.2" in notes
    assert notes.index("python -m remi.data_version list") < notes.index("python -m remi.data_version restore NAME") < notes.index("git switch --detach v0.0.1")
    assert notes.rstrip().endswith("/compare/v0.0.1...v0.0.2)")
    first = tool.release_notes("0.0.1", "", "- x", None)
    assert "Roll back" not in first and first.rstrip().endswith("/commits/v0.0.1)")


def test_a_nightly_leads_to_the_next_release():
    # before 0.0.1 is released, Nightlies lead to it; after, to the next patch
    assert tool.nightly_version("0.0.1", None, 10961) == "0.0.1-nightly.10961"
    assert tool.nightly_version("0.0.1", "v0.0.1", 5) == "0.0.2-nightly.5"
    # prepared but not tagged yet: the prepared version
    assert tool.nightly_version("0.1.0", "v0.0.1", 7) == "0.1.0-nightly.7"
    assert release.NIGHTLY_TAG_RE.match("v0.0.2-nightly.5") and tool.NIGHTLY_TAG_RE.match("v0.0.2-nightly.5")
    assert not tool.RELEASE_TAG_RE.match("v0.0.2-nightly.5") and tool.RELEASE_TAG_RE.match("v0.0.2")


def test_only_old_nightlies_are_pruned():
    # flat GitHub REST release entries: every Nightly but the replacement goes, drafts included
    entries = [
        {"tag_name": "v0.0.2-nightly.1", "prerelease": True},
        {"tag_name": "v0.0.2-nightly.2", "prerelease": True},  # the replacement being published
        {"tag_name": "v0.0.2-nightly.3", "prerelease": True, "draft": True},
        {"tag_name": "v0.0.2-nightly.0", "prerelease": False},  # promoted by hand
        {"tag_name": "v0.0.1-rc.1", "prerelease": True},  # not a Nightly
        {"tag_name": "v0.0.1", "prerelease": False},
    ]
    assert tool.nightlies_to_prune(entries, "v0.0.2-nightly.2") == ["v0.0.2-nightly.1", "v0.0.2-nightly.3"]


def test_grouped_commits_follow_conventional_prefixes():
    text = tool.grouped([("a1", "feat(anima): new thing"), ("b2", "fix!: breaking fix"), ("c3", "Merge something"), ("d4", "perf: faster")])
    assert text.index("### Added") < text.index("### Fixed") < text.index("### Performance") < text.index("### Other changes")
    assert "- fix!: breaking fix (b2)" in text


def _git(cwd: Path, *args: str) -> str:
    return subprocess.run(["git", "-C", str(cwd), *args], check=True, capture_output=True, text=True).stdout.strip()


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    _git(tmp_path, "init", "-q", "-b", "remi")
    _git(tmp_path, "config", "user.email", "test@example.invalid")
    _git(tmp_path, "config", "user.name", "test")
    _git(tmp_path, "config", "commit.gpgsign", "false")
    _git(tmp_path, "config", "tag.gpgsign", "false")
    (tmp_path / "f").write_text("1")
    _git(tmp_path, "add", "f")
    _git(tmp_path, "commit", "-q", "-m", "first")
    return tmp_path


def test_a_release_commit_gets_nightly_zero(repo: Path, monkeypatch):
    # HEAD on the release tag: the Nightly is vX.Y.Z-nightly.0, not the next patch's
    (repo / "remi" / "ui").mkdir(parents=True)
    (repo / "remi" / "ui" / "version.py").write_text('REMI_VERSION = "0.0.1"\n')
    _git(repo, "add", "remi")
    _git(repo, "commit", "-qm", "version")
    _git(repo, "tag", "v0.0.1")
    monkeypatch.setattr(tool, "ROOT", repo)
    assert tool.nightly_version_of("HEAD") == "0.0.1-nightly.0"


def test_the_running_build_names_its_channel(repo: Path, tmp_path_factory):
    assert release.detect(repo, version="0.0.1", stage="alpha").channel == "dev"
    _git(repo, "tag", "2.28.1")  # Forge's own tags are not Remi's
    assert release.detect(repo, version="0.0.1", stage="alpha").channel == "dev"
    _git(repo, "tag", "-a", "v0.0.1", "-m", "Remi 0.0.1 (alpha)")
    stable = release.detect(repo, version="0.0.1", stage="alpha")
    assert stable.channel == "stable" and stable.label == "0.0.1 (alpha)" and stable.build is None
    assert stable.describe() == f"0.0.1 (alpha), stable {stable.commit}"
    (repo / "f").write_text("2")
    _git(repo, "commit", "-qam", "second")
    _git(repo, "tag", "v0.0.2-nightly.1")
    nightly = release.detect(repo, version="0.0.1", stage="alpha")
    assert (nightly.channel, nightly.build, nightly.label) == ("nightly", "0.0.2-nightly.1", "0.0.2-nightly.1 (alpha)")
    assert nightly.as_dict() == {"version": "0.0.1", "stage": "alpha", "label": "0.0.2-nightly.1 (alpha)", "channel": "nightly", "commit": nightly.commit, "build": "0.0.2-nightly.1"}
    # no git checkout (a copied folder, a Docker image): only the version
    unknown = release.detect(tmp_path_factory.mktemp("copy"), version="0.0.1", stage="")
    assert (unknown.channel, unknown.commit, unknown.describe()) == ("unknown", None, "0.0.1")


# endregion

# region The workflows


def _workflow(name: str) -> dict:
    return yaml.safe_load((ROOT / ".github" / "workflows" / name).read_text(encoding="utf-8"))


def _on(workflow: dict) -> dict:
    return workflow.get("on") or workflow[True]


def test_release_workflow_gates_publishing_on_every_check():
    workflow = _workflow("release.yml")
    trigger = _on(workflow)
    assert list(trigger) == ["workflow_dispatch"]  # a maintainer publishes by hand; no push, no stable branch
    tag_input = trigger["workflow_dispatch"]["inputs"]["tag"]
    assert tag_input["required"] is True and tag_input["type"] == "string"
    assert workflow["env"]["TAG"] == "${{ inputs.tag }}"
    assert workflow["permissions"] == {"contents": "read"}
    jobs = workflow["jobs"]
    assert jobs["verify"]["if"] == "github.ref == 'refs/heads/remi'"
    assert jobs["check"]["uses"] == "./.github/workflows/check.yml" and jobs["windows"]["uses"] == "./.github/workflows/windows.yml"
    assert set(jobs["publish"]["needs"]) == {"verify", "check", "windows"}
    assert jobs["publish"]["permissions"] == {"contents": "write"}
    # every other job reads only
    assert all(job.get("permissions", {}).get("contents", "read") == "read" for name, job in jobs.items() if name != "publish")
    text = (ROOT / ".github" / "workflows" / "release.yml").read_text(encoding="utf-8")
    assert "tools/release.py check --tag" in text and "--latest" in text and "--force" not in text
    assert "stable" not in text
    # the called workflows run every job on the given commit
    for name in ("check.yml", "windows.yml"):
        called = _on(_workflow(name))["workflow_call"]["inputs"]["ref"]
        assert called["required"] is True


def test_nightly_workflow_publishes_prereleases_only():
    workflow = _workflow("nightly.yml")
    trigger = _on(workflow)["workflow_run"]
    assert trigger == {"workflows": ["check"], "types": ["completed"], "branches": ["remi"]}
    assert "concurrency" not in workflow  # the rolling group is the job's, not the workflow's
    job = workflow["jobs"]["nightly"]
    assert job["concurrency"] == {"group": "remi-nightly", "queue": "max", "cancel-in-progress": False}
    assert "refs/heads/remi" in job["if"] and "conclusion == 'success'" in job["if"] and "event == 'push'" in job["if"]
    assert job["permissions"] == {"contents": "write", "actions": "read"}
    text = (ROOT / ".github" / "workflows" / "nightly.yml").read_text(encoding="utf-8")
    assert "--target" in text and "nightly-prune --keep-tag" in text and "--draft=false" in text and "--latest=false" in text
    assert text.index('gh release edit "$tag"') < text.index('gh release delete "$old_tag"')


def test_check_workflow_runs_every_job_when_called():
    expected_changes_if = "${{ github.event_name != 'workflow_dispatch' && !inputs.ref }}"

    def _expected_job_if(output_name: str) -> str:
        return f"${{{{ always() && !cancelled() && (github.event_name == 'workflow_dispatch' || inputs.ref || (needs.changes.result == 'success' && needs.changes.outputs.{output_name} == 'true')) }}}}"

    jobs = _workflow("check.yml")["jobs"]
    assert jobs["changes"]["if"] == expected_changes_if
    for name, output_name in (("python", "python"), ("webui", "webui"), ("webui-e2e", "webui")):
        assert jobs[name]["if"] == _expected_job_if(output_name)

    windows_jobs = _workflow("windows.yml")["jobs"]
    assert windows_jobs["changes"]["if"] == expected_changes_if
    assert windows_jobs["windows"]["if"] == _expected_job_if("windows")


# endregion

# region remi/data_version.py


def _database(path: Path, rows: int = 1) -> None:
    with contextlib.closing(sqlite3.connect(path)) as db:
        db.execute("PRAGMA journal_mode=WAL")
        db.execute("CREATE TABLE IF NOT EXISTS t (n INTEGER)")
        db.executemany("INSERT INTO t VALUES (?)", [(n,) for n in range(rows)])
        db.commit()


def _rows(path: Path) -> int:
    with contextlib.closing(sqlite3.connect(path)) as db:
        return db.execute("SELECT count(*) FROM t").fetchone()[0]


def test_a_fresh_folder_is_stamped_without_a_snapshot(tmp_path: Path):
    root = tmp_path / "remi-data"
    assert data_version.prepare(root, version="0.0.1", commit="abc") is None
    assert data_version.read_stamp(root) == data_version.Stamp("0.0.1", data_version.DATA_GENERATION, "abc")
    assert not (root / data_version.BACKUPS).exists()
    # the same version again: nothing to do (a new commit is recorded)
    assert data_version.prepare(root, version="0.0.1", commit="def") is None
    assert data_version.read_stamp(root).commit == "def"


def test_another_version_snapshots_then_migrates(tmp_path: Path):
    root = tmp_path / "remi-data"
    root.mkdir()
    settings = tmp_path / "config.json"
    settings.write_text('{"a": 1}')
    with contextlib.closing(sqlite3.connect(root / "jobs.db")) as live:  # a WAL database with uncheckpointed pages
        live.execute("PRAGMA journal_mode=WAL")
        live.execute("PRAGMA wal_autocheckpoint=0")
        live.execute("CREATE TABLE t (n INTEGER)")
        live.executemany("INSERT INTO t VALUES (?)", [(n,) for n in range(3)])
        live.commit()
        ran = []
        # data written before the stamp existed: generation 1, "unversioned"
        taken = data_version.prepare(root, settings_file=settings, version="0.0.1", generation=3, migrations={2: lambda r: ran.append(2), 3: lambda r: ran.append(3)})
    assert taken is not None and taken.name.endswith("-unversioned-to-0.0.1")
    assert ran == [2, 3]
    assert _rows(taken / "jobs.db") == 3
    assert json.loads((taken / "config.json").read_text()) == {"a": 1}
    manifest = json.loads((taken / data_version.MANIFEST).read_text())
    assert manifest["from_version"] == "unversioned" and manifest["files"] == ["jobs.db", "config.json"]
    assert data_version.read_stamp(root).generation == 3
    # the next version: another snapshot, no migration left
    ran.clear()
    second = data_version.prepare(root, version="0.0.2", generation=3, migrations={2: lambda r: ran.append(2)})
    assert second is not None and second.name.endswith("-0.0.1-to-0.0.2") and ran == []


def test_newer_data_is_refused(tmp_path: Path, monkeypatch):
    root = tmp_path / "remi-data"
    data_version.write_stamp(root, data_version.Stamp("0.0.3", 2))
    _database(root / "files.db")
    with pytest.raises(data_version.NewerDataError, match=r"Remi 0\.0\.3 \(data generation 2\).*python -m remi.data_version"):
        data_version.prepare(root, version="0.0.2", generation=1)
    monkeypatch.setenv(data_version.ALLOW_NEWER_ENV, "1")
    assert data_version.prepare(root, version="0.0.2", generation=1) is not None
    assert data_version.read_stamp(root) == data_version.Stamp("0.0.2", 2, None)  # the generation is not lowered


def test_snapshots_are_capped(tmp_path: Path):
    root = tmp_path / "remi-data"
    root.mkdir()
    _database(root / "jobs.db")
    for n in range(1, 6):
        data_version.prepare(root, version=f"0.0.{n}")
    names = [directory.name for directory, _ in data_version.snapshots(root)]
    assert len(names) == data_version.KEEP
    assert [name.rsplit("-to-", 1)[1].split("-")[0] for name in names] == ["0.0.3", "0.0.4", "0.0.5"]


@pytest.mark.parametrize(
    "manifest",
    [
        None,
        {"from_version": "0.0.0", "to_version": "0.0.1", "files": [], "created_ns": "invalid"},
        {"from_version": "0.0.0", "to_version": "0.0.1", "files": [], "created_ns": float("inf")},
        {"from_version": "0.0.0", "to_version": "0.0.1", "files": [1]},
        {"files": []},
    ],
)
def test_malformed_manifest_does_not_block_upgrade_or_listing(tmp_path: Path, capsys, manifest):
    root = tmp_path / "remi-data"
    broken = root / data_version.BACKUPS / "broken"
    broken.mkdir(parents=True)
    path = broken / data_version.MANIFEST
    text = json.dumps(manifest)
    path.write_text(text, encoding="utf-8")
    _database(root / "jobs.db")

    taken = data_version.prepare(root, version="0.0.1")
    assert taken is not None
    assert data_version.main(["--data-dir", str(tmp_path), "list"]) == 0
    out = capsys.readouterr().out
    assert taken.name in out and broken.name not in out
    assert path.read_text(encoding="utf-8") == text


def test_restore_puts_a_snapshot_back(tmp_path: Path):
    root = tmp_path / "remi-data"
    root.mkdir()
    settings = tmp_path / "config.json"
    settings.write_text('{"v": 1}')
    _database(root / "jobs.db", rows=2)
    data_version.prepare(root, settings_file=settings, version="0.0.1")
    _database(root / "jobs.db", rows=5)  # 0.0.2 writes more
    settings.write_text('{"v": 2}')
    taken = data_version.prepare(root, settings_file=settings, version="0.0.2")
    assert taken is not None
    _database(root / "jobs.db", rows=1)
    safety = data_version.restore(root, taken.name, settings_file=settings)
    assert _rows(root / "jobs.db") == 7 and json.loads(settings.read_text()) == {"v": 2}
    assert _rows(safety / "jobs.db") == 8
    assert data_version.read_stamp(root).version == "0.0.1"
    with pytest.raises(FileNotFoundError):
        data_version.restore(root, "../outside")


def test_the_command_line_lists_and_restores(tmp_path: Path, capsys):
    data_dir = tmp_path
    root = data_dir / "remi-data"
    root.mkdir()
    _database(root / "jobs.db")
    data_version.prepare(root, version="0.0.1")
    assert data_version.main(["--data-dir", str(data_dir), "snapshot"]) == 0
    assert data_version.main(["--data-dir", str(data_dir), "list"]) == 0
    out = capsys.readouterr().out
    assert f"Remi 0.0.1 (data generation {data_version.DATA_GENERATION})" in out and "[manual] 0.0.1 -> 0.0.1" in out
    name = data_version.snapshots(root)[-1][0].name
    assert data_version.main(["--data-dir", str(data_dir), "restore", name]) == 0
    assert data_version.main(["--data-dir", str(data_dir), "restore", "missing"]) == 1
    err = capsys.readouterr().err
    assert "python -m remi.data_version list" in err


def test_copy_database_refuses_missing_source(tmp_path: Path):
    source = tmp_path / "missing.db"
    target = tmp_path / "target.db"
    with pytest.raises(FileNotFoundError):
        data_version._copy_database(source, target)
    assert not source.exists()
    assert not target.exists()


def _prepare_two_db_snapshot(tmp_path: Path) -> tuple[Path, Path, Path]:
    root = tmp_path / "remi-data"
    root.mkdir()
    settings = tmp_path / "config.json"
    settings.write_text('{"v": 1}', encoding="utf-8")
    _database(root / "jobs.db", rows=2)
    _database(root / "recipes.db", rows=3)
    data_version.prepare(root, settings_file=settings, version="0.0.1")
    taken = data_version.prepare(root, settings_file=settings, version="0.0.2")
    assert taken is not None
    # Mutate live state after snapshot so any accidental overwrite is detectable.
    _database(root / "jobs.db", rows=4)
    _database(root / "recipes.db", rows=5)
    settings.write_text('{"v": 2}', encoding="utf-8")
    return root, settings, taken


def test_restore_rejects_missing_snapshot_database_without_touching_live_data(tmp_path: Path, capsys):
    root, settings, taken = _prepare_two_db_snapshot(tmp_path)
    (taken / "recipes.db").unlink()
    backups_before = sorted(p.name for p in (root / data_version.BACKUPS).iterdir())

    with pytest.raises(data_version.RestoreError, match=r"missing 'recipes\.db'"):
        data_version.restore(root, taken.name, settings_file=settings)

    assert not (taken / "recipes.db").exists()
    assert _rows(root / "jobs.db") == 6
    assert _rows(root / "recipes.db") == 8
    assert json.loads(settings.read_text(encoding="utf-8")) == {"v": 2}
    assert data_version.read_stamp(root).version == "0.0.2"
    assert sorted(p.name for p in (root / data_version.BACKUPS).iterdir()) == backups_before

    assert data_version.main(["--data-dir", str(tmp_path), "restore", taken.name]) == 1
    err = capsys.readouterr().err
    assert "recipes.db" in err and "python -m remi.data_version list" in err
    assert sorted(p.name for p in (root / data_version.BACKUPS).iterdir()) == backups_before


def test_restore_rejects_corrupted_snapshot_database(tmp_path: Path, capsys):
    root, settings, taken = _prepare_two_db_snapshot(tmp_path)
    (taken / "recipes.db").write_bytes(b"not a valid sqlite database payload")
    backups_before = sorted(p.name for p in (root / data_version.BACKUPS).iterdir())

    with pytest.raises(data_version.RestoreError, match="failed integrity check"):
        data_version.restore(root, taken.name, settings_file=settings)

    assert _rows(root / "jobs.db") == 6
    assert _rows(root / "recipes.db") == 8
    assert json.loads(settings.read_text(encoding="utf-8")) == {"v": 2}
    assert data_version.read_stamp(root).version == "0.0.2"
    assert sorted(p.name for p in (root / data_version.BACKUPS).iterdir()) == backups_before

    assert data_version.main(["--data-dir", str(tmp_path), "restore", taken.name]) == 1
    err = capsys.readouterr().err
    assert "recipes.db" in err and "python -m remi.data_version list" in err


@pytest.mark.parametrize(
    "raw_manifest",
    [
        "{not valid json",
        "[]",
        "null",
        json.dumps({"from_generation": 1, "files": ["jobs.db"]}),
        json.dumps({"from_version": "", "from_generation": 1, "files": ["jobs.db"]}),
        json.dumps({"from_version": "0.0.1", "files": ["jobs.db"]}),
        json.dumps({"from_version": "0.0.1", "from_generation": "1", "files": ["jobs.db"]}),
        json.dumps({"from_version": "0.0.1", "from_generation": True, "files": ["jobs.db"]}),
        json.dumps({"from_version": "0.0.1", "from_generation": 1, "files": "jobs.db"}),
        json.dumps({"from_version": "0.0.1", "from_generation": 1, "files": [123]}),
        json.dumps({"from_version": "0.0.1", "from_generation": 1, "files": ["jobs.db", "jobs.db"]}),
        json.dumps({"from_version": "0.0.1", "from_generation": 1, "from_commit": 42, "files": ["jobs.db"]}),
        json.dumps({"from_version": "0.0.1", "from_generation": 1, "settings_file": 42, "files": ["jobs.db"]}),
    ],
)
def test_restore_rejects_malformed_manifest(tmp_path: Path, capsys, raw_manifest: str):
    root, settings, taken = _prepare_two_db_snapshot(tmp_path)
    (taken / data_version.MANIFEST).write_text(raw_manifest, encoding="utf-8")
    backups_before = sorted(p.name for p in (root / data_version.BACKUPS).iterdir())

    with pytest.raises(data_version.RestoreError):
        data_version.restore(root, taken.name, settings_file=settings)

    assert _rows(root / "jobs.db") == 6
    assert _rows(root / "recipes.db") == 8
    assert sorted(p.name for p in (root / data_version.BACKUPS).iterdir()) == backups_before

    assert data_version.main(["--data-dir", str(tmp_path), "restore", taken.name]) == 1
    err = capsys.readouterr().err
    assert "restore failed:" in err and "python -m remi.data_version list" in err


@pytest.mark.parametrize("bad_entry", ["../outside.db", "sub/jobs.db", "unexpected.txt", "/etc/passwd"])
def test_restore_rejects_path_traversal_and_unknown_files_in_manifest(tmp_path: Path, bad_entry: str):
    root, settings, taken = _prepare_two_db_snapshot(tmp_path)
    manifest = json.loads((taken / data_version.MANIFEST).read_text(encoding="utf-8"))
    manifest["files"] = [bad_entry]
    (taken / data_version.MANIFEST).write_text(json.dumps(manifest), encoding="utf-8")
    backups_before = sorted(p.name for p in (root / data_version.BACKUPS).iterdir())

    with pytest.raises(data_version.RestoreError, match="disallowed file entry"):
        data_version.restore(root, taken.name, settings_file=settings)

    assert _rows(root / "jobs.db") == 6
    assert _rows(root / "recipes.db") == 8
    assert sorted(p.name for p in (root / data_version.BACKUPS).iterdir()) == backups_before


def test_restore_validates_config_json_only_when_listed(tmp_path: Path):
    root, settings, taken = _prepare_two_db_snapshot(tmp_path)
    (taken / "config.json").unlink()
    backups_before = sorted(p.name for p in (root / data_version.BACKUPS).iterdir())

    with pytest.raises(data_version.RestoreError, match=r"missing 'config\.json'"):
        data_version.restore(root, taken.name, settings_file=settings)
    assert sorted(p.name for p in (root / data_version.BACKUPS).iterdir()) == backups_before

    manifest = json.loads((taken / data_version.MANIFEST).read_text(encoding="utf-8"))
    manifest["files"] = [entry for entry in manifest["files"] if entry != "config.json"]
    (taken / data_version.MANIFEST).write_text(json.dumps(manifest), encoding="utf-8")

    data_version.restore(root, taken.name, settings_file=settings)
    assert _rows(root / "jobs.db") == 2
    assert _rows(root / "recipes.db") == 3
    assert json.loads(settings.read_text(encoding="utf-8")) == {"v": 2}


def test_restore_stages_databases_atomically_and_cleans_up_on_copy_failure(tmp_path: Path, monkeypatch, capsys):
    root, settings, taken = _prepare_two_db_snapshot(tmp_path)
    real_copy = data_version._copy_database

    def failing_copy(source: Path, target: Path, *, readonly: bool = False) -> None:
        if readonly and source.name == "recipes.db":
            target.write_bytes(b"partial")
            raise sqlite3.OperationalError("simulated copy failure")
        real_copy(source, target, readonly=readonly)

    monkeypatch.setattr(data_version, "_copy_database", failing_copy)

    with pytest.raises(sqlite3.OperationalError, match="simulated copy failure"):
        data_version.restore(root, taken.name, settings_file=settings)

    assert _rows(root / "jobs.db") == 6
    assert _rows(root / "recipes.db") == 8
    assert json.loads(settings.read_text(encoding="utf-8")) == {"v": 2}
    assert data_version.read_stamp(root).version == "0.0.2"
    assert not list(root.glob("*.restore.tmp*"))

    assert data_version.main(["--data-dir", str(tmp_path), "restore", taken.name]) == 1
    err = capsys.readouterr().err
    assert "simulated copy failure" in err and "python -m remi.data_version list" in err
    assert not list(root.glob("*.restore.tmp*"))


def test_restore_clears_stale_wal_sidecars_when_swapping(tmp_path: Path):
    root = tmp_path / "remi-data"
    root.mkdir()
    _database(root / "jobs.db", rows=2)
    data_version.prepare(root, version="0.0.1")
    taken = data_version.prepare(root, version="0.0.2")
    assert taken is not None
    # Create uncheckpointed WAL sidecar on live jobs.db.
    (root / "jobs.db-wal").write_bytes(b"stale wal bytes")
    (root / "jobs.db-shm").write_bytes(b"stale shm bytes")

    data_version.restore(root, taken.name)
    assert not (root / "jobs.db-wal").exists()
    assert not (root / "jobs.db-shm").exists()
    assert _rows(root / "jobs.db") == 2


def test_generation_2_upgrades_a_generation_1_folder_in_place(tmp_path):
    """Generation 1 ignored a queued job's ``mlx_model`` (it would run on
    Forge); generation 2 adds the stage-cache identity column to the same
    database — a snapshot first, the row history preserved."""

    from remi.jobs.store import CHAIN_SCHEMA, JobStore

    root = tmp_path / "remi-data"
    root.mkdir()
    store = JobStore(root / "jobs.db")
    mlx_job = store.add("txt2img", {"prompt": "x"}, {}, meta={"mlx_model": "schnell"})
    store.close()
    with contextlib.closing(sqlite3.connect(root / "jobs.db")) as db:
        db.executescript(CHAIN_SCHEMA)  # the generation-1 stage_cache: no output_identities
        db.execute("INSERT INTO stage_cache (stage_hash, kind, output_file_ids, created) VALUES ('v3', 'generate', '[]', 1.0)")
        db.commit()
    data_version.write_stamp(root, data_version.Stamp(ui_version.REMI_VERSION, 1))

    def columns(path: Path) -> list[str]:
        with contextlib.closing(sqlite3.connect(path)) as db:
            return [row[1] for row in db.execute("PRAGMA table_info(stage_cache)")]

    taken = data_version.prepare(root)
    assert taken is not None
    assert "output_identities" not in columns(taken / "jobs.db")  # the snapshot kept the old layout
    assert "output_identities" in columns(root / "jobs.db")
    with contextlib.closing(sqlite3.connect(root / "jobs.db")) as db:
        assert db.execute("SELECT count(*) FROM stage_cache").fetchone()[0] == 1  # nothing duplicated
        # a row written before the column existed has no identity: it fails closed on reuse
        assert db.execute("SELECT output_identities FROM stage_cache WHERE stage_hash = 'v3'").fetchone()[0] is None
    assert data_version.read_stamp(root).generation == 2
    # the queued MLX job survived the migration
    store = JobStore(root / "jobs.db")
    try:
        assert store.get(mlx_job.id).meta["mlx_model"] == "schnell"
    finally:
        store.close()
    # the migration is safe to run again, and the stamped folder needs nothing more
    data_version._to_2(root)
    assert data_version.prepare(root) is None
    with contextlib.closing(sqlite3.connect(root / "jobs.db")) as db:
        assert db.execute("SELECT count(*) FROM stage_cache").fetchone()[0] == 1
    # an older build refuses the upgraded folder
    with pytest.raises(data_version.NewerDataError):
        data_version.prepare(root, version="0.0.0", generation=1)
    # and the snapshot restores data a generation-1 build reads (stamp and schema)
    data_version.restore(root, taken.name)
    assert data_version.read_stamp(root).generation == 1
    assert "output_identities" not in columns(root / "jobs.db")


# endregion
