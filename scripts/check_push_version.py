"""Require a higher RPT4MVEE release version on branch pushes."""

import argparse
import re
import subprocess
import sys

from release import ROOT, project_version, read_release, version_key


def remote_default_branch_sha(remote_name):
    """Use a locally known default branch as the baseline for new branches."""
    for branch in ("HEAD", "main", "master"):
        ref = f"refs/remotes/{remote_name}/{branch}"
        result = subprocess.run(
            ["git", "rev-parse", "--verify", "--quiet", ref + "^{commit}"],
            cwd=ROOT,
            capture_output=True,
        )
        if result.returncode == 0:
            return result.stdout.strip().decode("ascii")
    return None


def main(updates, remote_name):
    """Validate the committed tip of every branch update sent by Git."""
    for number, line in enumerate(updates, 1):
        if not line.strip():
            continue
        fields = line.split()
        if len(fields) != 4:
            raise ValueError(
                f"Expected four fields on pre-push line {number}."
            )
        _, local, branch, remote = fields
        if not all(
            re.fullmatch(r"[a-fA-F0-9]{40}|[a-fA-F0-9]{64}", oid)
            for oid in (local, remote)
        ):
            raise ValueError(f"Invalid Git object ID on line {number}.")
        if not branch.startswith("refs/heads/") or not local.strip("0"):
            continue  # Tags and deletions do not publish a branch tip.

        version, _ = read_release(local)
        baseline = (
            remote
            if remote.strip("0")
            else remote_default_branch_sha(remote_name)
        )
        if baseline is None:
            print(f"{branch}: initial release {version}, no known baseline.")
            continue
        try:
            previous = project_version(baseline)
        except subprocess.CalledProcessError as error:
            raise ValueError(
                f"Cannot read the baseline for {branch}. Fetch the remote "
                "and check its pyproject.toml before retrying."
            ) from error
        if version_key(version) <= version_key(previous):
            raise ValueError(
                f"{branch}: pushed version {version} must be higher than "
                f"{previous}. Update pyproject.toml and HISTORY.md together."
            )
        print(f"{branch}: {previous} -> {version}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--remote-name", default="origin")
    parser.add_argument("--remote-location", help=argparse.SUPPRESS)
    try:
        main(sys.stdin, parser.parse_args().remote_name)
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        sys.exit(f"ERROR: {error}")
