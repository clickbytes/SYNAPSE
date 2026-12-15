#!/usr/bin/env python3
"""Verify inventoried build files offline; loaded dependency coverage is unverified."""

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path, PureWindowsPath


SHA256 = re.compile(r"^[0-9a-f]{64}$")


def verify_build_files(root, files):
    """Compare listed relative paths and SHA-256 values without executing files."""
    root = Path(root).resolve(strict=True)
    if not root.is_dir():
        raise ValueError("build root must be a directory")
    if not isinstance(files, list) or not files:
        raise ValueError("file inventory must be a non-empty list")
    reports = []
    used = []
    seen = set()
    for entry in files:
        report = {"path": None, "expected_sha256": None, "observed_sha256": None, "status": "failed", "error": None}
        reports.append(report)
        try:
            if not isinstance(entry, dict):
                raise ValueError("inventory entry must be an object")
            name, expected = entry.get("path"), entry.get("sha256")
            report.update(path=name if isinstance(name, str) else None,
                          expected_sha256=expected if isinstance(expected, str) else None)
            if not isinstance(name, str) or not name:
                raise ValueError("path must be a non-empty relative path")
            windows = PureWindowsPath(name)
            if windows.anchor or ":" in name or ".." in windows.parts or not windows.parts:
                raise ValueError("path must remain relative to build root")
            candidate = Path(*windows.parts)
            if not isinstance(expected, str) or not SHA256.fullmatch(expected):
                raise ValueError("sha256 must be a lowercase SHA-256 digest")
            if name in seen:
                raise ValueError("duplicate inventory path")
            seen.add(name)
            path = (root / candidate).resolve(strict=True)
            if root not in path.parents or not path.is_file():
                raise ValueError("file must resolve inside build root")
            if any(path.samefile(previous) for previous in used):
                raise ValueError("duplicate or aliased inventory file")
            used.append(path)
            digest = hashlib.sha256()
            with path.open("rb") as source:
                for block in iter(lambda: source.read(1024 * 1024), b""):
                    digest.update(block)
            report["observed_sha256"] = digest.hexdigest()
            if report["observed_sha256"] != expected:
                raise ValueError("SHA-256 mismatch")
            report["status"] = "pass"
        except (OSError, ValueError, TypeError) as exc:
            report["error"] = str(exc)
    return {"schema": "synapse-build-file-verification/draft",
            "status": "pass" if all(item["status"] == "pass" for item in reports) else "failed",
            "loaded_dependency_coverage": "unverified", "scientific_acceptance": "unverified", "files": reports}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root")
    parser.add_argument("inventory", help="JSON array of path and sha256 objects")
    args = parser.parse_args(argv)
    try:
        files = json.loads(Path(args.inventory).read_text(encoding="utf-8"))
        report = verify_build_files(args.root, files)
    except (OSError, UnicodeError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps(report, indent=2, allow_nan=False))
    return 0 if report["status"] == "pass" else 1


if __name__ == "__main__":
    sys.exit(main())
