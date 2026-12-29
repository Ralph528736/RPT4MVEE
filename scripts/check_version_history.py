"""Validate the RPT4MVEE version and latest HISTORY.md release."""

import argparse
import subprocess
import sys

from release import ROOT, project_version, read_release, version_key


def main(*, check_only=False):
    """Check working files on request and the staged release by default."""
    if check_only:
        version, released = read_release()
        print(f"Working release: {version} ({released})")
        return

    version, released = read_release("")
    print(f"Staged release: {version} ({released})")
    head = subprocess.run(
        ["git", "rev-parse", "--verify", "--quiet", "HEAD"],
        cwd=ROOT,
        stdout=subprocess.DEVNULL,
    )
    if head.returncode == 1:
        return  # First commit in a new repository.
    head.check_returncode()
    previous = project_version("HEAD")
    if version_key(version) < version_key(previous):
        raise ValueError(
            f"Staged version {version} is older than HEAD ({previous})."
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check-only", action="store_true", help="Check working files only."
    )
    try:
        main(check_only=parser.parse_args().check_only)
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        sys.exit(f"ERROR: {error}")
