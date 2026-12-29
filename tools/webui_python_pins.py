"""Resolve the minimal Python package pins needed by the SPA CI job.

The ``webui`` job in ``.github/workflows/check.yml`` runs the ``api-docs`` tests
without installing ``torch`` or the rest of the backend runtime. Instead of
hardcoding a duplicate list of versions in the workflow (which drifts whenever
Dependabot bumps ``requirements.txt`` or ``requirements-dev.txt``), this helper
reads exact ``==`` pins for the seven allowlisted packages from the repository's
requirements files and fails fast if any pin is missing or conflicting.

    python tools/webui_python_pins.py
    python tools/webui_python_pins.py --output /tmp/webui-python-pins.txt
"""

from __future__ import annotations

import argparse
import re
import sys
from collections.abc import Iterable, Sequence
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MINIMAL_WEBUI_PACKAGES: tuple[str, ...] = (
    "pytest",
    "fastapi",
    "starlette",
    "pydantic",
    "pydantic-core",
    "httpx",
    "Pillow",
)
DEFAULT_REQUIREMENTS: tuple[Path, ...] = (
    ROOT / "requirements.txt",
    ROOT / "requirements-dev.txt",
)

_PIN_RE = re.compile(r"([A-Za-z0-9_.-]+)\s*==\s*([A-Za-z0-9_+.!-]+)(?:\s+#.*)?")


def _normalize_name(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def parse_pinned_versions(requirement_files: Iterable[Path] = DEFAULT_REQUIREMENTS) -> dict[str, str]:
    """Return ``{normalized_name: exact_version}`` for all ``==`` pins in ``requirement_files``."""
    pins: dict[str, str] = {}
    sources: dict[str, Path] = {}
    for req_path in requirement_files:
        for line in req_path.read_text(encoding="utf-8").splitlines():
            stripped = line.strip()
            if not stripped or stripped.startswith("#"):
                continue
            match = _PIN_RE.fullmatch(stripped)
            if match is None:
                continue
            pkg_key = _normalize_name(match.group(1))
            version = match.group(2)
            previous = pins.get(pkg_key)
            if previous is not None and previous != version:
                raise ValueError(f"conflicting == pins for {match.group(1)!r}: {previous!r} ({sources[pkg_key]}) vs {version!r} ({req_path})")
            pins[pkg_key] = version
            sources[pkg_key] = req_path
    return pins


def resolve_pins(
    packages: Sequence[str] = MINIMAL_WEBUI_PACKAGES,
    requirement_files: Iterable[Path] = DEFAULT_REQUIREMENTS,
) -> list[str]:
    """Resolve exact ``pkg==version`` strings for ``packages`` from ``requirement_files``."""
    req_list = tuple(requirement_files)
    pins = parse_pinned_versions(req_list)
    missing: list[str] = []
    resolved: list[str] = []
    for pkg in packages:
        version = pins.get(_normalize_name(pkg))
        if version is None:
            missing.append(pkg)
        else:
            resolved.append(f"{pkg}=={version}")
    if missing:
        req_names = ", ".join(str(path) for path in req_list)
        raise ValueError(f"missing exact == pin(s) for {', '.join(missing)} in {req_names}")
    return resolved


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Emit exact == pins for the minimal SPA CI Python environment.")
    parser.add_argument(
        "--requirements",
        dest="requirements",
        type=Path,
        nargs="+",
        default=list(DEFAULT_REQUIREMENTS),
        help="Requirement files to read exact == pins from (default: requirements.txt requirements-dev.txt).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Write resolved pins to this file instead of stdout.",
    )
    args = parser.parse_args(argv)
    try:
        lines = resolve_pins(MINIMAL_WEBUI_PACKAGES, args.requirements)
    except (OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    text = "".join(f"{line}\n" for line in lines)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text, encoding="utf-8", newline="\n")
    else:
        sys.stdout.write(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
