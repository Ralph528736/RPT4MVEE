"""Refresh requirements from staged project metadata and the local venv."""

import re
import subprocess
import sys
import sysconfig
import tomllib
from importlib.metadata import distributions
from pathlib import Path

from release import ROOT, read_source, update_generated

HEADER = "# Generated from pyproject.toml and .venv"
FOOTER = "# End of generated requirements"
OLD_HEADER = "# Overige pakketten uit .venv (automatisch gegenereerd)"
NAME = r"[A-Za-z0-9](?:[A-Za-z0-9._-]*[A-Za-z0-9])?"
PACKAGE = re.compile(NAME + r"(?=[\s<>=!~;@\[]|$)")


def key(name):
    """Normalize distribution names for comparison."""
    return re.sub(r"[-_.]+", "-", name).lower()


def package_name(entry):
    """Read the distribution name from a requirement."""
    match = PACKAGE.match(entry)
    if not match:
        raise ValueError(f"Unsupported requirement: {entry}")
    return key(match.group())


def render(original, installed, project):
    """Preserve manual requirements and regenerate the managed section."""
    newline = "\r\n" if b"\r\n" in original else "\n"
    lines = original.decode("utf-8-sig").splitlines()
    for start, line in enumerate(lines):
        if line == OLD_HEADER:
            for entry in lines[start + 1 :]:
                if entry.strip() and not re.fullmatch(
                    NAME + r">=\S+,<\d+", entry
                ):
                    raise ValueError(
                        "Move manual entries above the generated section."
                    )
            lines = lines[:start]
            break
        if line == HEADER:
            if lines[-1] != FOOTER:
                raise ValueError(
                    "Keep manual entries above the generated section."
                )
            lines = lines[:start]
            break

    known = {key(project["name"]), "pip", "setuptools", "wheel"}
    for line in lines:
        entry = line.strip()
        if entry and not entry.startswith("#"):
            known.add(package_name(entry))

    extras = {}
    for entry in project.get("dependencies", []):
        name = package_name(entry)
        if name not in known:
            extras[name] = entry
    for dist in installed:
        name = dist.metadata["Name"]
        if not name or not re.fullmatch(NAME, name):
            raise ValueError("Invalid package name in .venv")
        if key(name) in known or key(name) in extras:
            continue
        version = dist.version
        if not re.fullmatch(
            r"\d+(?:\.\d+)*(?:(?:a|b|rc)\d+)?(?:\.post\d+)?(?:\.dev\d+)?",
            version,
        ):
            raise ValueError(
                f"Specify a manual requirement for {name} ({version})."
            )
        major = int(re.match(r"\d+", version)[0])
        extras[key(name)] = f"{name}>={version},<{major + 1}"
    while lines and not lines[-1].strip():
        lines.pop()
    if extras:
        lines.extend(
            ["", HEADER, *(extras[k] for k in sorted(extras)), FOOTER]
        )
    encoding = "utf-8-sig" if original.startswith(b"\xef\xbb\xbf") else "utf-8"
    return (newline.join(lines) + newline).encode(encoding)


def main():
    """Only collect packages from the repository's own virtual environment."""
    if (
        Path(sys.prefix).resolve() != (ROOT / ".venv").resolve()
        or sys.prefix == sys.base_prefix
    ):
        raise ValueError("Run using the repository's .venv Python.")
    project = tomllib.loads(read_source("pyproject.toml", ""))["project"]
    paths = {sysconfig.get_path(k) for k in ("purelib", "platlib")}
    installed = list(distributions(path=sorted(paths)))
    update_generated(
        "requirements.txt", lambda data: render(data, installed, project)
    )


if __name__ == "__main__":
    try:
        main()
    except (
        ValueError,
        KeyError,
        OSError,
        subprocess.CalledProcessError,
    ) as error:
        sys.exit(f"ERROR: {error}")
