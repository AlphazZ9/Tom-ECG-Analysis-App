"""changelog.d/ fragments and their gathering into CHANGELOG.md."""
import datetime as dt

import pytest

from tools import changelog as cl

BASE = """# Changelog

Intro.

## Unreleased

### Results
- old result

## 6.3.0 — 2026-12-10

### Added
- older
"""


def test_every_fragment_in_the_repository_is_readable():
    for path in cl.fragment_files():
        cl.parse_sections(path.read_text(encoding="utf-8"), path.name)


def test_the_real_changelog_still_collects():
    text = cl.CHANGELOG.read_text(encoding="utf-8")
    frags = [(p.name, p.read_text(encoding="utf-8"))
             for p in cl.fragment_files()]
    out = cl.collect(text, frags)
    assert out.count(cl.UNRELEASED) == 1
    assert "## 6.3.0" in out


def test_fragments_join_existing_sections_in_the_usual_order():
    out = cl.collect(BASE, [
        ("a.md", "### Added\n- new feature\n"),
        ("b.md", "### Results\n- new result\n  continued\n\n### Fixed\n- bug\n"),
    ])
    section = out.split("## Unreleased")[1].split("## 6.3.0")[0]
    assert section.index("- old result") < section.index("- new result")
    assert section.index("### Results") < section.index("### Added") \
        < section.index("### Fixed")
    assert "  continued" in section
    assert out.endswith("- older\n")


def test_version_names_the_section_and_unreleased_is_created_when_missing():
    base = BASE.replace("## Unreleased\n\n### Results\n- old result\n\n", "")
    out = cl.collect(base, [("a.md", "### Added\n- x\n")], version="v6.4.0",
                     today=dt.date(2026, 12, 12))
    assert "## 6.4.0 — 2026-12-12\n\n### Added\n- x\n\n## 6.3.0" in out
    assert cl.UNRELEASED not in out
    assert out.index("Intro.") < out.index("## 6.4.0")


@pytest.mark.parametrize("bad", [
    "- no heading\n",
    "## Wrong level\n- x\n",
    "### Results\n\n",
])
def test_malformed_fragments_are_refused(bad):
    with pytest.raises(cl.FragmentError):
        cl.parse_sections(bad, "bad.md")
