"""Print one version's section of CHANGELOG.md, ready to publish as release notes.

The release workflow runs this for the pushed tag and hands the result to
``gh release create --notes-file``, so the GitHub Release lists exactly what
the changelog says about that version. A tag whose version has no changelog
section fails the build before anything is published.

Paragraphs and list items are put back on one line each: GitHub renders a
single newline inside release notes as a line break, which would chop the
changelog's hard-wrapped text mid-sentence. Code blocks and tables are left
as they are.

Example:
    python scripts/release_notes.py v2.1.0
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

DEFAULT_CHANGELOG = Path(__file__).resolve().parent.parent / "CHANGELOG.md"

_SECTION = re.compile(r"^## \[(?P<version>[^\]]+)\]")
_LINK_REFERENCE = re.compile(r"^\[(?P<label>[^\]]+)\]:\s*(?P<url>\S+)")
_FENCE = re.compile(r"^\s*(```|~~~)")
_LIST_ITEM = re.compile(r"^\s*([-*+]|\d+[.)])\s+")
# Lines that must stay on a line of their own: headings, tables, block
# quotes, raw HTML, admonitions and horizontal rules.
_STANDALONE = re.compile(r"^\s*(#{1,6}\s|\||>|<|!!!|\?\?\?|(-{3,}|\*{3,}|_{3,})\s*$)")


def _unwrap(text: str) -> str:
    """Join hard-wrapped lines so each paragraph and list item is one line.

    Args:
        text: Markdown text.

    Returns:
        The same Markdown with only its line breaks changed: fenced code
        blocks, tables, headings and intentional hard breaks (two trailing
        spaces or a backslash) are preserved.
    """
    out: list[str] = []
    in_fence = False
    joinable = False  # may the next plain line be appended to out[-1]?
    for line in text.splitlines():
        if _FENCE.match(line):
            in_fence = not in_fence
            out.append(line)
            joinable = False
        elif in_fence:
            out.append(line)
        elif not line.strip():
            out.append("")
            joinable = False
        elif _STANDALONE.match(line):
            out.append(line.rstrip())
            joinable = False
        else:
            hard_break = line.endswith(("  ", "\\"))
            if joinable and not _LIST_ITEM.match(line):
                out[-1] += " " + line.strip()
            else:
                out.append(line.rstrip())
            if line.endswith("  "):
                out[-1] += "  "  # stripped above; keep the intentional break
            joinable = not hard_break
    return "\n".join(out)


def extract(changelog: str, version: str) -> str:
    """Return the release notes for one version.

    Args:
        changelog: The full text of ``CHANGELOG.md``.
        version: The version to look up, with or without a leading ``v``
            (so a tag name such as ``v2.1.0`` works as-is).

    Returns:
        The body of the ``## [version]`` section, unwrapped, followed by a
        "Full changelog" link when the changelog defines a ``[version]: url``
        reference. Newline-terminated.

    Raises:
        LookupError: If the changelog has no section for ``version``, or the
            section is empty.
    """
    version = version.removeprefix("v")
    lines = changelog.splitlines()

    start = None
    for index, line in enumerate(lines):
        match = _SECTION.match(line)
        if match and match["version"] == version:
            start = index + 1
            break
    if start is None:
        raise LookupError(f"CHANGELOG.md has no section for version {version}")

    body: list[str] = []
    for line in lines[start:]:
        if _SECTION.match(line) or _LINK_REFERENCE.match(line):
            break
        body.append(line)
    notes = _unwrap("\n".join(body)).strip()
    if not notes:
        raise LookupError(f"the CHANGELOG.md section for version {version} is empty")

    for line in lines:
        reference = _LINK_REFERENCE.match(line)
        if reference and reference["label"] == version:
            notes += f"\n\n**Full changelog:** {reference['url']}"
            break
    return notes + "\n"


def main(argv: list[str] | None = None) -> None:
    """Print the release notes for a version, or fail if there are none.

    Args:
        argv: Argument vector; defaults to ``sys.argv`` when ``None``.
    """
    parser = argparse.ArgumentParser(
        description="Print one version's CHANGELOG.md section as release notes."
    )
    parser.add_argument("version", help="Version or tag name, e.g. 2.1.0 or v2.1.0.")
    parser.add_argument(
        "--changelog",
        type=Path,
        default=DEFAULT_CHANGELOG,
        help="Path to the changelog (default: CHANGELOG.md in the repository root).",
    )
    args = parser.parse_args(argv)
    try:
        notes = extract(args.changelog.read_text(encoding="utf-8"), args.version)
    except LookupError as exc:
        print(f"error: {exc}", file=sys.stderr)
        raise SystemExit(1) from None
    sys.stdout.write(notes)


if __name__ == "__main__":
    main()
