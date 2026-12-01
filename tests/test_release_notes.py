"""Tests for the release-notes extractor used by the release workflow.

``scripts/release_notes.py`` is a script rather than a package module, so it
is loaded by path.
"""

from __future__ import annotations

import importlib.util
import re
import sys
from pathlib import Path

import pytest

_ROOT = Path(__file__).parent.parent
_SPEC = importlib.util.spec_from_file_location(
    "release_notes", _ROOT / "scripts" / "release_notes.py"
)
assert _SPEC is not None and _SPEC.loader is not None
release_notes = importlib.util.module_from_spec(_SPEC)
sys.modules["release_notes"] = release_notes
_SPEC.loader.exec_module(release_notes)

CHANGELOG = """\
# Changelog

Intro text.

## [Unreleased]

## [2.1.0] — 2026-12-01

The 2.1 release is about
reliability.

### Added

- **Benchmark.** Runs the real
  pipeline over a dataset.
  - a nested item that
    wraps
- Second item.

```bash
syncalong a b \\
    --flag
```

| a | b |
|---|---|
| 1 | 2 |

## [2.0.1] — 2026-07-24

### Fixed

- A fix.

[Unreleased]: https://example.test/compare/v2.1.0...HEAD
[2.1.0]: https://example.test/compare/v2.0.1...v2.1.0
[2.0.1]: https://example.test/compare/v2.0.0...v2.0.1
"""

EXPECTED_2_1_0 = """\
The 2.1 release is about reliability.

### Added

- **Benchmark.** Runs the real pipeline over a dataset.
  - a nested item that wraps
- Second item.

```bash
syncalong a b \\
    --flag
```

| a | b |
|---|---|
| 1 | 2 |

**Full changelog:** https://example.test/compare/v2.0.1...v2.1.0
"""


class TestExtract:
    def test_returns_the_section_unwrapped_with_a_compare_link(self):
        # GitHub renders single newlines in release notes as line breaks, so
        # hard-wrapped paragraphs and list items must come out on one line;
        # code blocks and tables must come out untouched.
        assert release_notes.extract(CHANGELOG, "2.1.0") == EXPECTED_2_1_0

    def test_accepts_a_tag_name(self):
        assert release_notes.extract(CHANGELOG, "v2.1.0") == EXPECTED_2_1_0

    def test_last_section_stops_at_the_link_references(self):
        assert release_notes.extract(CHANGELOG, "2.0.1") == (
            "### Fixed\n\n- A fix.\n\n"
            "**Full changelog:** https://example.test/compare/v2.0.0...v2.0.1\n"
        )

    def test_no_compare_link_without_a_reference(self):
        text = "## [1.0.0] — 2026-01-01\n\nFirst release.\n"
        assert release_notes.extract(text, "1.0.0") == "First release.\n"

    def test_intentional_hard_breaks_are_kept(self):
        text = "## [1.0.0] — x\n\nfirst line  \nsecond line\\\nthird\nline\n"
        assert release_notes.extract(text, "1.0.0") == (
            "first line  \nsecond line\\\nthird line\n"
        )

    def test_missing_version_is_an_error(self):
        with pytest.raises(LookupError, match="no section for version 2.2.0"):
            release_notes.extract(CHANGELOG, "v2.2.0")

    def test_empty_section_is_an_error(self):
        with pytest.raises(LookupError, match="empty"):
            release_notes.extract(CHANGELOG, "Unreleased")

    def test_a_similar_version_does_not_match(self):
        with pytest.raises(LookupError):
            release_notes.extract(CHANGELOG, "2.1")


class TestMain:
    def test_prints_the_notes(self, tmp_path, capsys):
        path = tmp_path / "CHANGELOG.md"
        path.write_text(CHANGELOG, encoding="utf-8")
        release_notes.main(["v2.1.0", "--changelog", str(path)])
        assert capsys.readouterr().out == EXPECTED_2_1_0

    def test_missing_section_fails_with_a_clear_message(self, tmp_path, capsys):
        path = tmp_path / "CHANGELOG.md"
        path.write_text(CHANGELOG, encoding="utf-8")
        with pytest.raises(SystemExit) as excinfo:
            release_notes.main(["v9.9.9", "--changelog", str(path)])
        assert excinfo.value.code == 1
        captured = capsys.readouterr()
        assert captured.out == ""
        assert "no section for version 9.9.9" in captured.err


class TestThisRepository:
    """The real changelog and workflow, so a release cannot surprise us."""

    TEXT = (_ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
    VERSIONS = re.findall(r"^## \[(\d+\.\d+\.\d+)\]", TEXT, flags=re.MULTILINE)

    def test_changelog_has_versions(self):
        assert len(self.VERSIONS) >= 5

    @pytest.mark.parametrize("version", VERSIONS)
    def test_every_version_yields_notes_with_the_same_words(self, version):
        notes = release_notes.extract(self.TEXT, version)
        body = notes.split("\n**Full changelog:**")[0]
        start = self.TEXT.index(f"## [{version}]")
        raw = self.TEXT[self.TEXT.index("\n", start) :]
        end = re.search(r"^(## \[|\[[^\]]+\]: )", raw, flags=re.MULTILINE)
        raw = raw[: end.start()] if end else raw
        # Unwrapping may only change whitespace, never the words.
        assert body.split() == raw.split()

    def test_newest_version_has_a_compare_link(self):
        notes = release_notes.extract(self.TEXT, self.VERSIONS[0])
        assert f"...v{self.VERSIONS[0]}" in notes.splitlines()[-1]

    def test_release_workflow_publishes_the_changelog_section(self):
        workflow = (_ROOT / ".github" / "workflows" / "release.yml").read_text(
            encoding="utf-8"
        )
        assert "scripts/release_notes.py" in workflow
        assert "--notes-file" in workflow
