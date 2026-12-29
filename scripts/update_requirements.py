"""Refresh requirements from staged project metadata and the local venv."""

import re
import subprocess
import sys
import sysconfig
import tomllib
from importlib.metadata import distributions
from pathlib import Path

from release import ROOT, read_source, update_generated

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
    """Keep the three header lines and rebuild one sorted dependency list."""
    newline = "\r\n" if b"\r\n" in original else "\n"
    header = original.decode("utf-8-sig").splitlines()[:3]
    if len(header) != 3 or not all(line.startswith("#") for line in header):
        raise ValueError("Expected three comment lines atop requirements.txt.")

    excluded = {key(project["name"]), "pip", "setuptools", "wheel"}
    requirements = {}
    dev = project.get("optional-dependencies", {}).get("dev", [])
    for entry in [*project.get("dependencies", []), *dev]:
        name = package_name(entry)
        if name not in excluded:
            requirements[name] = entry

    for dist in installed:
        name = dist.metadata["Name"]
        if not name or not re.fullmatch(NAME, name):
            raise ValueError("Invalid package name in .venv")
        normalized = key(name)
        if normalized in excluded or normalized in requirements:
            continue
        version = dist.version
        if not re.fullmatch(
            r"\d+(?:\.\d+)*(?:(?:a|b|rc)\d+)?(?:\.post\d+)?(?:\.dev\d+)?",
            version,
        ):
            raise ValueError(
                f"Declare a range for {name} ({version}) in pyproject.toml."
            )
        major = int(re.match(r"\d+", version)[0])
        requirements[normalized] = f"{name}>={version},<{major + 1}"

    lines = [*header, "", *(requirements[k] for k in sorted(requirements))]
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
