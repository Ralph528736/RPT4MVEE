"""Read RPT4MVEE release metadata from the working tree, index or a commit."""

import re
import subprocess
import tomllib
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROJECT = "rpt-4-mvee"
VERSION = re.compile(r"(\d+)\.(\d+)\.(\d+)(?:(a|b|rc)(\d+))?")


def git(*args):
    """Run Git from the repository root, preserving the hook's index."""
    return subprocess.check_output(["git", *args], cwd=ROOT)


def read_source(path, ref=None):
    """Read the working copy (None), index (empty string), or a Git ref."""
    if ref is None:
        return (ROOT / path).read_text(encoding="utf-8-sig")
    return git("show", f"{ref}:{path}").decode("utf-8-sig")


def version_key(version):
    """Sort numeric releases and their alpha, beta and RC versions."""
    match = VERSION.fullmatch(version) if isinstance(version, str) else None
    if not match:
        raise ValueError(
            f"Invalid version {version!r}. Expected MAJOR.MINOR.PATCH "
            "with optional aN, bN or rcN."
        )
    major, minor, patch, phase, serial = match.groups()
    rank = {"a": 0, "b": 1, "rc": 2, None: 3}[phase]
    return int(major), int(minor), int(patch), rank, int(serial or 0)


def project_version(ref=None):
    """Validate project identity and read the canonical version."""
    try:
        project = tomllib.loads(read_source("pyproject.toml", ref))["project"]
        if project["name"] != PROJECT:
            raise ValueError(f"Expected [project].name = {PROJECT!r}.")
        version = project["version"]
    except (KeyError, TypeError, tomllib.TOMLDecodeError) as error:
        raise ValueError(
            f"Invalid pyproject.toml metadata: {error}"
        ) from error
    version_key(version)
    return version


def first_release(history):
    """Find the first published heading, ignoring fenced examples."""
    fence = None
    for line in history.splitlines():
        if fence:
            if fence.fullmatch(line):
                fence = None
            continue
        opening = re.match(r" {0,3}(`{3,}|~{3,})", line)
        if opening:
            marker = opening[1]
            fence = re.compile(r" {0,3}" + marker + marker[0] + r"*\s*")
            continue
        heading = re.fullmatch(r" {0,3}##[ \t]+(.+)", line)
        if not heading or heading[1].strip().casefold() == "unreleased":
            continue
        release = re.fullmatch(
            r"(\S+)\s+[-–—]\s+(\d{4}-\d{2}-\d{2})", heading[1].strip()
        )
        if not release:
            raise ValueError(
                "Expected '## VERSION - YYYY-MM-DD' in HISTORY.md, "
                f"found {line!r}."
            )
        version, released = release.groups()
        version_key(version)
        try:
            date.fromisoformat(released)
        except ValueError as error:
            raise ValueError(f"Invalid HISTORY.md date: {released}") from error
        return version, released
    raise ValueError("No published release in HISTORY.md.")


def read_release(ref=None):
    """Require the project version to match the latest history entry."""
    version = project_version(ref)
    latest, released = first_release(read_source("HISTORY.md", ref))
    if version != latest:
        raise ValueError(
            f"pyproject.toml version {version} does not match the first "
            f"published release in HISTORY.md ({latest})."
        )
    return version, released


def update_generated(name, render):
    """Stage generated changes only when manual content matches the index."""
    path = ROOT / name
    staged = git("show", f":{name}")
    original = path.read_bytes()
    updated = render(original)
    if original.replace(b"\r\n", b"\n") != staged.replace(b"\r\n", b"\n"):
        expected = render(staged)
        if expected == staged and updated == original:
            return
        if updated.replace(b"\r\n", b"\n") != expected.replace(b"\r\n", b"\n"):
            raise ValueError(
                f"{name} has unstaged manual edits. Stage or stash them "
                "before regenerating the file."
            )
    elif original == updated:
        return
    if path.read_bytes() != original or git("show", f":{name}") != staged:
        raise ValueError(
            f"{name} changed during generation. Retry the commit."
        )
    if updated != original:
        path.write_bytes(updated)
    git("add", "--", name)
    print(f"Updated and staged {name}")
