"""Remi's releases and Nightly prereleases (docs/remi-webui/releasing.md).

    python3 tools/release.py draft [--since REF]        # commits since the last release, grouped, for CHANGELOG.md
    python3 tools/release.py prepare 0.0.2 [--stage S]  # REMI_VERSION and CHANGELOG.md: "Unreleased" becomes 0.0.2
    python3 tools/release.py check [--tag v0.0.2]       # version, changelog (and tag) agree
    python3 tools/release.py notes [--version 0.0.2]    # the GitHub release notes of a release
    python3 tools/release.py title [--version 0.0.2]    # the GitHub release title
    python3 tools/release.py nightly-version [--ref SHA] # 0.0.2-nightly.5: the Nightly of a commit
    python3 tools/release.py nightly-notes [--ref SHA]  # the GitHub notes of that Nightly
    python3 tools/release.py nightly-prune --keep-tag TAG  # older Nightly tags, from a GitHub release JSON array

Standard library only, and remi/ is read as text: the release workflows run it with the
runner's Python, without the WebUI's requirements.
"""

from __future__ import annotations

import argparse
import datetime
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VERSION_FILE = ROOT / "remi" / "ui" / "version.py"
CHANGELOG = ROOT / "CHANGELOG.md"
REPOSITORY = "https://github.com/beautifulrem/forge-neo-remi"

VERSION_RE = re.compile(r"^(?P<major>0|[1-9]\d*)\.(?P<minor>0|[1-9]\d*)\.(?P<patch>0|[1-9]\d*)$")
STAGE_RE = re.compile(r"^[a-z]*$")
RELEASE_TAG_RE = re.compile(r"^v(?P<version>\d+\.\d+\.\d+)$")
NIGHTLY_TAG_RE = re.compile(r"^v(?P<version>\d+\.\d+\.\d+)-nightly\.(?P<n>\d+)$")
RELEASE_TAG_GLOB = "v[0-9]*.[0-9]*.[0-9]*"
HEADING_RE = re.compile(r"^## (?P<title>.+?)\s*$", re.M)
SECTION_TITLE_RE = re.compile(r"^(?P<version>\d+\.\d+\.\d+)(?: \((?P<stage>[a-z]+)\))? - (?P<date>\d{4}-\d{2}-\d{2})$")
UNRELEASED = "Unreleased"
NOTES_COMMITS = 200
GROUPS = (("feat", "Added"), ("fix", "Fixed"), ("perf", "Performance"), ("docs", "Documentation"), ("test", "Tests"), ("", "Other changes"))


class ReleaseError(Exception):
    pass


# region Version and changelog


def read_version(text: str | None = None) -> tuple[str, str]:
    text = VERSION_FILE.read_text(encoding="utf-8") if text is None else text
    version = re.search(r'^REMI_VERSION = "([^"]*)"', text, re.M)
    stage = re.search(r'^REMI_RELEASE_STAGE = "([^"]*)"', text, re.M)
    if not version:
        raise ReleaseError(f"{VERSION_FILE.relative_to(ROOT)} has no REMI_VERSION")
    return version[1], stage[1] if stage else ""  # commits before the stage existed have none


def write_version(text: str, version: str, stage: str) -> str:
    text = re.sub(r'^REMI_VERSION = "[^"]*"', f'REMI_VERSION = "{version}"', text, count=1, flags=re.M)
    return re.sub(r'^REMI_RELEASE_STAGE = "[^"]*"', f'REMI_RELEASE_STAGE = "{stage}"', text, count=1, flags=re.M)


def label(version: str, stage: str) -> str:
    return f"{version} ({stage})" if stage else version


def sections(changelog: str) -> list[tuple[str, str]]:
    """``[(title, body)]`` of the ``## `` sections, in file order."""

    headings = list(HEADING_RE.finditer(changelog))
    return [(match["title"], changelog[match.end() : headings[i + 1].start() if i + 1 < len(headings) else len(changelog)].strip()) for i, match in enumerate(headings)]


def section_for(changelog: str, version: str) -> tuple[str, str, str]:
    """The ``(stage, date, body)`` of a release's section."""

    for title, body in sections(changelog):
        match = SECTION_TITLE_RE.match(title)
        if match and match["version"] == version:
            return match["stage"] or "", match["date"], body
    raise ReleaseError(f"CHANGELOG.md has no section for {version} (a heading '## {version} (stage) - YYYY-MM-DD')")


def check(version: str, stage: str, changelog: str, *, tag: str | None = None, released: bool = False) -> list[str]:
    """What is wrong; ``released``: the version's section must exist (a tag is being published)."""

    problems = []
    if not VERSION_RE.match(version):
        problems.append(f"REMI_VERSION {version!r} is not X.Y.Z (the stage goes in REMI_RELEASE_STAGE)")
    if not STAGE_RE.match(stage):
        problems.append(f"REMI_RELEASE_STAGE {stage!r} is not a lowercase word")
    titles = [title for title, _ in sections(changelog)]
    if not titles or titles[0] != UNRELEASED:
        problems.append("CHANGELOG.md's first section must be '## Unreleased'")
    seen = set()
    for title in titles[1:]:
        match = SECTION_TITLE_RE.match(title)
        if not match:
            problems.append(f"CHANGELOG.md heading '## {title}' is not '## X.Y.Z (stage) - YYYY-MM-DD'")
        elif match["version"] in seen:
            problems.append(f"CHANGELOG.md has two sections for {match['version']}")
        else:
            seen.add(match["version"])
    if tag is not None:
        released = True
        if tag != f"v{version}":
            problems.append(f"tag {tag} does not match REMI_VERSION {version} (expected v{version})")
    if released:
        try:
            section_stage, _date, body = section_for(changelog, version)
        except ReleaseError as error:
            problems.append(str(error))
        else:
            if section_stage != stage:
                problems.append(f"CHANGELOG.md's {version} section says ({section_stage or 'no stage'}), REMI_RELEASE_STAGE is {stage!r}")
            if not body:
                problems.append(f"CHANGELOG.md's {version} section is empty")
    return problems


def _key(version: str) -> tuple[int, ...]:
    return tuple(map(int, version.split(".")))


def prepare(version_text: str, changelog: str, version: str, stage: str, date: str) -> tuple[str, str]:
    """``(version.py, CHANGELOG.md)`` with ``version`` set and "Unreleased" moved under it."""

    if not VERSION_RE.match(version):
        raise ReleaseError(f"{version!r} is not X.Y.Z")
    found = sections(changelog)
    released = [match["version"] for title, _ in found if (match := SECTION_TITLE_RE.match(title))]
    if released and _key(version) <= max(map(_key, released)):
        raise ReleaseError(f"{version} is not newer than the released {max(released, key=_key)}")
    if not found or found[0][0] != UNRELEASED:
        raise ReleaseError("CHANGELOG.md's first section must be '## Unreleased'")
    if not found[0][1]:
        raise ReleaseError("'## Unreleased' is empty: write the release's changes there first (tools/release.py draft)")
    heading = f"## {UNRELEASED}\n"
    changelog = changelog.replace(heading, f"{heading}\n## {label(version, stage)} - {date}\n", 1)
    return write_version(version_text, version, stage), changelog


# endregion

# region Git


def git(*args: str) -> str:
    done = subprocess.run(["git", "-C", str(ROOT), *args], capture_output=True, text=True, check=False)
    if done.returncode != 0:
        raise ReleaseError(f"git {' '.join(args)}: {done.stderr.strip()}")
    return done.stdout.strip()


def last_release_tag(ref: str = "HEAD") -> str | None:
    """The newest release tag (``vX.Y.Z``, no Nightly) that ``ref`` contains."""

    try:
        return git("describe", "--tags", "--abbrev=0", "--match", RELEASE_TAG_GLOB, "--exclude", "*-*", ref)
    except ReleaseError:
        return None


def nightly_version(version: str, last_tag: str | None, commits_since: int) -> str:
    """The Nightly of a commit: the version it leads to, ``-nightly.<commits since the last release>``.
    REMI_VERSION is that version until it has been released; then it is the next patch."""

    base = version
    if last_tag == f"v{version}":
        major, minor, patch = map(int, version.split("."))
        base = f"{major}.{minor}.{patch + 1}"
    return f"{base}-nightly.{commits_since}"


def nightly_version_of(ref: str) -> str:
    version, _stage = read_version(git("show", f"{ref}:remi/ui/version.py"))
    tag = last_release_tag(ref)
    count = int(git("rev-list", "--count", f"{tag}..{ref}" if tag else ref))
    return nightly_version(version, tag if count else None, count)


def commits(since: str | None, ref: str = "HEAD", limit: int | None = None) -> list[tuple[str, str]]:
    args = ["log", "--no-merges", "--format=%h%x09%s"]
    if limit:
        args.append(f"--max-count={limit}")
    args.append(f"{since}..{ref}" if since else ref)
    out = git(*args)
    entries = (line.partition("\t") for line in out.splitlines())
    return [(sha, subject) for sha, separator, subject in entries if separator]


def grouped(entries: list[tuple[str, str]]) -> str:
    buckets: dict[str, list[str]] = {name: [] for _, name in GROUPS}
    for sha, subject in entries:
        kind = re.match(r"^(\w+)(?:\([^)]*\))?!?:", subject)
        name = next((name for prefix, name in GROUPS if prefix and kind and kind[1] == prefix), "Other changes")
        buckets[name].append(f"- {subject} ({sha})")
    return "\n\n".join(f"### {name}\n\n" + "\n".join(lines) for name, lines in buckets.items() if lines)


# endregion

# region Notes


def release_notes(version: str, stage: str, body: str, previous: str | None) -> str:
    tag = f"v{version}"
    compare = f"{REPOSITORY}/compare/{previous}...{tag}" if previous else f"{REPOSITORY}/commits/{tag}"
    stage_line = f"Remi's {stage} series is still in early development. Expect changes between releases.\n\n" if stage else ""
    parts = [
        f"{stage_line}{body}",
        "---",
        f"**Install** with `git clone --branch {tag} {REPOSITORY}.git`. In an existing checkout, stop Remi and run `git fetch origin --tags && git switch --detach {tag}`. Start Remi as usual.",
    ]
    if previous:
        parts.append(f"**Roll back to {previous}**")
        steps = [
            "1. Stop Remi. Before switching versions, run `python -m remi.data_version list` in Remi's Python environment.",
            "2. Find the pre-upgrade snapshot and run `python -m remi.data_version restore NAME` with its name.",
            f"3. After the restore succeeds, run `git switch --detach {previous}` and restart Remi.",
        ]
        parts.append("\n".join(steps))
        parts.append(f"[Custom data paths and snapshot details]({REPOSITORY}/blob/{tag}/docs/remi-webui/usage.md#updating-and-rolling-back)")
    parts.append(f"[Full changes]({compare})")
    return "\n\n".join(parts) + "\n"


def nightly_notes(nightly: str, stage: str, ref: str, last_tag: str | None, unreleased: str) -> str:
    sha = git("rev-parse", ref)
    entries = commits(last_tag, ref, NOTES_COMMITS + 1)
    more = len(entries) > NOTES_COMMITS
    listed = grouped(entries[:NOTES_COMMITS])
    since = f"since {last_tag}" if last_tag else "so far"
    compare = f"{REPOSITORY}/compare/{last_tag}...{sha}" if last_tag else f"{REPOSITORY}/commits/{sha}"
    parts = [
        f"**Nightly** prerelease {label(nightly, stage)}, built from `{sha[:9]}` on the `remi` branch after its checks passed. Only the current Nightly is kept. For everyday use, pick the [latest formal release]({REPOSITORY}/releases/latest).",
        f"Try it: `git fetch origin --tags && git switch --detach v{nightly}`. To return to a formal release, check out its `vX.Y.Z` tag. Remi saves a snapshot of `remi-data/` before a new version first opens it (`python -m remi.data_version list`).",
    ]
    if unreleased:
        parts.append(f"## Unreleased changes (CHANGELOG.md)\n\n{unreleased}")
    parts.append(f"## Commits {since}\n\n{listed or '(none)'}" + (f"\n\n… and more: {compare}" if more else f"\n\nCompare: {compare}"))
    return "\n\n".join(parts) + "\n"


def nightlies_to_prune(releases: list[dict], keep_tag: str) -> list[str]:
    """Older Nightly releases or drafts, excluding the specific replacement tag."""
    return [entry["tag_name"] for entry in releases if entry.get("prerelease") and (tag := entry.get("tag_name", "")) != keep_tag and NIGHTLY_TAG_RE.fullmatch(tag)]


# endregion


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    draft_p = sub.add_parser("draft")
    draft_p.add_argument("--since", default=None, help="default: the last release tag")
    prepare_p = sub.add_parser("prepare")
    prepare_p.add_argument("version")
    prepare_p.add_argument("--stage", default=None, help="default: the current REMI_RELEASE_STAGE")
    prepare_p.add_argument("--date", default=datetime.date.today().isoformat())
    check_p = sub.add_parser("check")
    check_p.add_argument("--tag", default=None)
    for name in ("notes", "title"):
        command = sub.add_parser(name)
        command.add_argument("--version", default=None)
        command.add_argument("--ref", help="read the version and changelog from this commit")
    for name in ("nightly-version", "nightly-notes", "nightly-title"):
        sub.add_parser(name).add_argument("--ref", default="HEAD")
    sub.add_parser("nightly-prune").add_argument("--keep-tag", required=True)
    args = parser.parse_args(argv)

    try:
        version, stage = read_version()
        if args.command == "draft":
            since = args.since or last_release_tag()
            print(grouped(commits(since)) or "(no commits)")
        elif args.command == "prepare":
            new_stage = stage if args.stage is None else args.stage
            version_text, changelog = prepare(VERSION_FILE.read_text(encoding="utf-8"), CHANGELOG.read_text(encoding="utf-8"), args.version, new_stage, args.date)
            VERSION_FILE.write_text(version_text, encoding="utf-8")
            CHANGELOG.write_text(changelog, encoding="utf-8")
            print(f"Remi {label(args.version, new_stage)} prepared. Review, then:\n  git commit -am 'release: {args.version}'\n  git tag -a v{args.version} -m 'Remi {label(args.version, new_stage)}'\n  git push origin remi v{args.version}\n  gh workflow run release.yml --ref remi -f tag=v{args.version}")
        elif args.command == "check":
            problems = check(version, stage, CHANGELOG.read_text(encoding="utf-8"), tag=args.tag)
            for problem in problems:
                print(f"error: {problem}", file=sys.stderr)
            if problems:
                return 1
            print(f"ok: Remi {label(version, stage)}" + (f", tag {args.tag}" if args.tag else ""))
        elif args.command in ("notes", "title"):
            target = args.version or (read_version(git("show", f"{args.ref}:remi/ui/version.py"))[0] if args.ref else version)
            changelog = git("show", f"{args.ref}:CHANGELOG.md") if args.ref else CHANGELOG.read_text(encoding="utf-8")
            section_stage, _date, body = section_for(changelog, target)
            if args.command == "title":
                print(f"Remi {label(target, section_stage)}")
            else:
                print(release_notes(target, section_stage, body, last_release_tag(f"v{target}^")), end="")
        elif args.command in ("nightly-version", "nightly-title"):
            nightly = nightly_version_of(args.ref)
            ref_stage = read_version(git("show", f"{args.ref}:remi/ui/version.py"))[1]
            print(nightly if args.command == "nightly-version" else f"Remi {nightly} ({', '.join(filter(None, (ref_stage, 'Nightly')))})")
        elif args.command == "nightly-notes":
            nightly = nightly_version_of(args.ref)
            try:
                text = git("show", f"{args.ref}:CHANGELOG.md")
            except ReleaseError:  # a commit before CHANGELOG.md
                text = ""
            unreleased = next((body for title, body in sections(text) if title == UNRELEASED), "")
            print(nightly_notes(nightly, read_version(git("show", f"{args.ref}:remi/ui/version.py"))[1], args.ref, last_release_tag(args.ref), unreleased), end="")
        elif args.command == "nightly-prune":
            for tag in nightlies_to_prune(json.load(sys.stdin), args.keep_tag):
                print(tag)
    except ReleaseError as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
