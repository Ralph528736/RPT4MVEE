"""Update the README release details and repository tree from staged files."""

import ast
import re
import subprocess
import sys

from release import ROOT, git, read_release, update_generated

BLOCK = re.compile(
    r"^##[ \t]+Repo structure[ \t]*\r?\n(?:[ \t]*\r?\n)*"
    r"^```text[ \t]*(?P<nl>\r?\n)(?P<body>.*?)^```[ \t]*\r?$",
    re.M | re.S | re.I,
)


def description(path, data):
    """Use a short description without exposing local command lines."""
    if path == "github_update.txt":
        return "Local release instructions."
    if path == "requirements.txt":
        return "Python dependencies."
    if b"\0" in data:
        return ""
    text = data.decode("utf-8-sig", errors="replace").strip()
    if path.lower().endswith((".py", ".pyw", ".pyi")):
        try:
            doc = ast.get_docstring(ast.parse(data))
            if doc:
                paragraph = re.split(r"\n\s*\n", doc.strip())[0]
                return re.split(
                    r"(?<=[.!?])\s+", " ".join(paragraph.split()), 1
                )[0]
        except (SyntaxError, ValueError, UnicodeError):
            pass
    lines = text.splitlines()
    while lines and (
        not lines[0].strip() or lines[0].startswith(("#!", "@echo off"))
    ):
        lines.pop(0)
    if not lines:
        return ""
    match = re.match(
        r"^\s*(# +|// +|-- +|:: +|REM +|<!-- *|/\* *)(.*)", lines[0], re.I
    )
    if match:
        text = match[2].split("-->")[0].split("*/")[0]
        if match[1].strip() in {"#", "//", "--"} and not path.lower().endswith(
            ".md"
        ):
            for line in lines[1:]:
                if not line.startswith(match[1]):
                    break
                text += " " + line[len(match[1]) :]
    elif path.lower().endswith((".md", ".rst", ".txt")):
        text = lines[0]
    else:
        return ""
    paragraph = re.split(r"\n\s*\n", text.strip())[0]
    return re.split(r"(?<=[.!?])\s+", " ".join(paragraph.split()), 1)[0]


def staged_tree():
    """Build the tree from the index, omitting tracked cache files."""
    tree = {}
    with subprocess.Popen(
        ["git", "cat-file", "--batch"],
        cwd=ROOT,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
    ) as proc:
        for record in git("ls-files", "--stage", "-z").split(b"\0"):
            if not record:
                continue
            info, raw = record.split(b"\t", 1)
            mode, oid, stage = info.split()
            if stage != b"0":
                raise ValueError("Resolve Git conflicts first.")
            path = raw.decode("utf-8")
            if "__pycache__" in path.split("/") or path.endswith(
                (".pyc", ".pyo")
            ):
                continue
            node = tree
            *folders, name = path.split("/")
            for folder in folders:
                node = node.setdefault(folder, {})
            node[name] = ""
            if not mode.startswith(b"100"):
                continue
            proc.stdin.write(oid + b"\n")
            proc.stdin.flush()
            _, kind, size = proc.stdout.readline().split()
            size = int(size)
            data = proc.stdout.read(min(size, 1024 * 1024))
            remaining = size - len(data)
            while remaining:
                chunk = proc.stdout.read(min(remaining, 65536))
                if not chunk:
                    raise ValueError("Incomplete Git object.")
                remaining -= len(chunk)
            if proc.stdout.read(1) != b"\n":
                raise ValueError("Cannot read Git object.")
            node[name] = description(path, data)
    if proc.returncode:
        raise ValueError("Git failed to read staged files.")
    return tree


def rows(tree, prefix=""):
    """Yield labelled tree rows with files before directories."""
    names = sorted(
        tree, key=lambda n: (isinstance(tree[n], dict), n.casefold(), n)
    )
    for i, name in enumerate(names):
        last = i == len(names) - 1
        value = tree[name]
        label = (
            prefix + ("`-- " if last else "|-- ") + " ".join(name.splitlines())
        )
        if isinstance(value, dict):
            yield label + "/", ""
            yield from rows(value, prefix + ("    " if last else "|   "))
        else:
            yield label, value


def update_header(text, version, released):
    """Update only the two release fields before the first section."""
    section = re.search(r"(?m)^##[ \t]+", text)
    end = section.start() if section else len(text)
    header = text[:end]
    for label, value in (("Version", version), ("Last updated", released)):
        pattern = re.compile(
            r"^(\*\*" + re.escape(label) + r":\*\*[ \t]+)\S+([ \t]*\r?)$", re.M
        )
        header, count = pattern.subn(lambda m: m[1] + value + m[2], header)
        if count != 1:
            raise ValueError(
                f"Expected one '**{label}:** value' in the README header."
            )
    return header + text[end:]


def update_tree(text):
    """Replace the repository tree while preserving surrounding Markdown."""
    if not re.search(r"(?im)^##[ \t]+Repo structure[ \t]*\r?$", text):
        return text
    matches = list(BLOCK.finditer(text))
    if len(matches) != 1:
        raise ValueError(
            "Expected one fenced text block under '## Repo structure'."
        )
    block = matches[0]
    root = "RPT4MVEE/"
    entries = list(rows(staged_tree()))
    width = max(len(label) for label, _ in entries) + 2
    lines = [root] + [
        label.ljust(width) + "# " + note if note else label
        for label, note in entries
    ]
    start, end = block.span("body")
    return text[:start] + block["nl"].join(lines + [""]) + text[end:]


def main():
    """Generate the README from the release staged for this commit."""
    version, released = read_release("")

    def render(original):
        """Keep the original file encoding and line endings."""
        text = update_header(original.decode("utf-8"), version, released)
        return update_tree(text).encode("utf-8")

    update_generated("README.md", render)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, subprocess.CalledProcessError) as error:
        sys.exit(f"ERROR: {error}")
