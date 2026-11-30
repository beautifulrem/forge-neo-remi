"""Which Remi is running: its release (``REMI_VERSION`` and stage), its update channel and commit.

Releases are tagged ``v<version>`` on the ``remi`` branch and published by
``.github/workflows/release.yml``, which moves the ``stable`` branch to the tag.
Every push to ``remi`` that passes the checks is published as a Nightly
prerelease, ``v<next version>-nightly.<n>`` (``.github/workflows/nightly.yml``),
which GitHub never marks as the latest release (docs/remi-webui/releasing.md).

An installation on a release tag is on the stable channel, one on a Nightly tag
on the nightly channel, and any other commit (the ``remi`` branch between
Nightlies, a local change) is a development build of the version it follows.
Without git (a copied folder, a Docker image built without ``.git``) only the
version is known.
"""

from __future__ import annotations

import functools
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path

from remi.ui.version import REMI_RELEASE_STAGE, REMI_VERSION

ROOT = Path(__file__).resolve().parents[1]
TAG_PREFIX = "v"
NIGHTLY_TAG_RE = re.compile(r"^v(?P<version>\d+\.\d+\.\d+-nightly\.\d+)$")


def tag_for(version: str) -> str:
    """The git tag of a release or prerelease: ``v0.0.1``, ``v0.0.2-nightly.5``."""

    return f"{TAG_PREFIX}{version}"


def label(version: str = REMI_VERSION, stage: str = REMI_RELEASE_STAGE) -> str:
    """``0.0.1 (alpha)``, or the bare version for a series without a stage."""

    return f"{version} ({stage})" if stage else version


@dataclass(frozen=True)
class Release:
    version: str
    stage: str
    channel: str
    """``stable`` (the checkout is the release tag), ``nightly`` (a Nightly tag), ``dev`` (any other commit) or ``unknown`` (no git)."""
    commit: str | None
    """The short commit hash, when git can tell."""
    build: str | None = None
    """The Nightly's version (``0.0.2-nightly.5``) on the nightly channel."""

    @property
    def label(self) -> str:
        return label(self.build or self.version, self.stage)

    def describe(self) -> str:
        """One line for the console, the Server page and bug reports: ``0.0.1 (alpha), dev 391521d04``."""

        if self.commit is None:
            return self.label
        return f"{self.label}, {self.channel} {self.commit}"

    def as_dict(self) -> dict[str, str | None]:
        return {"version": self.version, "stage": self.stage, "label": self.label, "channel": self.channel, "commit": self.commit, "build": self.build}


def _git(root: Path, *args: str) -> str | None:
    if not (root / ".git").exists():  # not a checkout: never the git repository of a folder above it
        return None
    try:
        done = subprocess.run(["git", "-C", str(root), *args], capture_output=True, text=True, timeout=5, check=False)
    except (OSError, subprocess.SubprocessError):
        return None
    return done.stdout.strip() if done.returncode == 0 else None


def detect(root: Path = ROOT, *, version: str = REMI_VERSION, stage: str = REMI_RELEASE_STAGE) -> Release:
    commit = _git(root, "rev-parse", "--short=9", "HEAD")
    if not commit:
        return Release(version, stage, "unknown", None)
    tags = (_git(root, "tag", "--points-at", "HEAD", "--list", f"{TAG_PREFIX}*") or "").split()
    if tag_for(version) in tags:
        return Release(version, stage, "stable", commit)
    builds = sorted((match["version"] for tag in tags if (match := NIGHTLY_TAG_RE.match(tag))), key=lambda v: int(v.rsplit(".", 1)[1]))
    if builds:
        return Release(version, stage, "nightly", commit, builds[-1])
    return Release(version, stage, "dev", commit)


@functools.cache
def current() -> Release:
    """The running checkout's release (looked up once per process)."""

    return detect()
