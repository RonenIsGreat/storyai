#!/usr/bin/env python
"""Verify requirements.lock.txt against requirements.txt (S2).

Standalone verifier: stdlib only, no third-party imports. Run from the repo
root (or anywhere — paths are resolved relative to this file):

    .venv\\Scripts\\python.exe scripts/check_lockfile.py

Checks:
  (a) every direct dependency in requirements.txt is ==-pinned AND has at
      least one hash in requirements.lock.txt;
  (b) 'requests' is absent from the lock;
  (c) every non-comment, non-header lock line is ==-pinned and carries a
      hash.

Exits 0 on success; exits 1 with a clear message on any violation.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
REQUIREMENTS_TXT = REPO_ROOT / "requirements.txt"
LOCKFILE = REPO_ROOT / "requirements.lock.txt"

_REQ_NAME_RE = re.compile(r"^([A-Za-z0-9][A-Za-z0-9._-]*)")
_LOCK_REQ_RE = re.compile(r"^([A-Za-z0-9][A-Za-z0-9._-]*)==")


def normalize_name(name: str) -> str:
    """PEP 503 normalization: lowercase, collapse runs of -_. to '-'."""
    return re.sub(r"[-_.]+", "-", name).lower()


def logical_lines(text: str) -> list[str]:
    """Join backslash-continued lines (pip-compile hash layout) into one line."""
    lines: list[str] = []
    buf = ""
    for raw in text.splitlines():
        if raw.rstrip().endswith("\\"):
            buf += raw.rstrip()[:-1] + " "
        else:
            buf += raw
            lines.append(buf)
            buf = ""
    if buf:
        lines.append(buf)
    return lines


def parse_requirement_names(path: Path) -> set[str]:
    """Normalized project names declared in a requirements file."""
    names: set[str] = set()
    for line in logical_lines(path.read_text(encoding="utf-8")):
        line = line.strip()
        if not line or line.startswith("#") or line.startswith("-"):
            continue
        # Drop inline comments and environment markers.
        line = line.split("#", 1)[0].split(";", 1)[0].strip()
        if not line:
            continue
        match = _REQ_NAME_RE.match(line)
        if match:
            names.add(normalize_name(match.group(1)))
    return names


def parse_lock(path: Path) -> tuple[dict[str, list[str]], list[str]]:
    """Return ({normalized name: [lines]}, [violations]) for lock lines."""
    pinned: dict[str, list[str]] = {}
    violations: list[str] = []
    for lineno, line in enumerate(
        logical_lines(path.read_text(encoding="utf-8")), start=1
    ):
        line = line.strip()
        if not line or line.startswith("#") or line.startswith("-"):
            continue  # comment, header, or pip option line
        match = _LOCK_REQ_RE.match(line)
        if not match:
            violations.append(f"lock line {lineno} is not ==-pinned: {line!r}")
            continue
        name = normalize_name(match.group(1))
        if "--hash=" not in line:
            violations.append(f"lock line {lineno} for {name} carries no --hash")
        pinned.setdefault(name, []).append(line)
    return pinned, violations


def main() -> int:
    problems: list[str] = []

    if not REQUIREMENTS_TXT.is_file():
        print(f"FAIL: missing {REQUIREMENTS_TXT}", file=sys.stderr)
        return 1
    if not LOCKFILE.is_file():
        print(f"FAIL: missing {LOCKFILE}", file=sys.stderr)
        return 1

    direct = parse_requirement_names(REQUIREMENTS_TXT)
    if not direct:
        problems.append("requirements.txt declares no direct dependencies")

    pinned, lock_violations = parse_lock(LOCKFILE)
    problems.extend(lock_violations)

    # (a) every direct dependency is ==-pinned AND has at least one hash.
    for name in sorted(direct):
        if name not in pinned:
            problems.append(f"direct dependency {name!r} is missing from the lock")
        elif not any("--hash=" in line for line in pinned[name]):
            problems.append(f"direct dependency {name!r} has no hash in the lock")

    # (b) requests is absent from the lock.
    if "requests" in pinned:
        problems.append("'requests' must not appear in the lock")

    if problems:
        print("FAIL: requirements.lock.txt violates the lock contract:", file=sys.stderr)
        for problem in problems:
            print(f"  - {problem}", file=sys.stderr)
        return 1

    print(
        f"OK: {len(direct)} direct dependencies pinned+hashed; "
        f"{len(pinned)} locked packages; requests absent."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
