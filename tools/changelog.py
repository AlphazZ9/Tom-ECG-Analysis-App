"""Gather the changelog fragments of ``changelog.d/`` into ``CHANGELOG.md``.

Each pull request adds its own small file in ``changelog.d/`` instead of
editing ``CHANGELOG.md``, so two pull requests open at the same time never
conflict. A fragment is Markdown: one or more ``### Section`` headings
(Results, Faster, Tools, Added, Fixed, For developers...), each followed by
its entries, written exactly as they will read in the changelog.

    python -m tools.changelog                   # preview, changes nothing
    python -m tools.changelog --collect         # into "## Unreleased"
    python -m tools.changelog --collect --version 6.4.0
                                                # same, then names the section
                                                # "## 6.4.0 — <today>"

``--collect`` deletes the fragments it gathered: commit both together.
"""
from __future__ import annotations

import argparse
import datetime as _dt
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FRAGMENTS_DIR = ROOT / "changelog.d"
CHANGELOG = ROOT / "CHANGELOG.md"
UNRELEASED = "## Unreleased"

# Order of the sections inside a version; others follow, in order of arrival.
SECTION_ORDER = ["Results", "Faster", "Tools", "Added", "Changed", "Fixed",
                 "For developers"]

_SECTION_RE = re.compile(r"^### +(.+?)\s*$")


class FragmentError(ValueError):
    pass


def fragment_files(directory: Path = FRAGMENTS_DIR) -> list[Path]:
    """The fragments, oldest name first (README.md is the folder's notice)."""
    if not directory.is_dir():
        return []
    return sorted(p for p in directory.glob("*.md")
                  if p.name.lower() != "readme.md")


def parse_sections(text: str, source: str = "<text>") -> dict[str, list[str]]:
    """``{section: body lines}`` of a fragment or of a version's body."""
    sections: dict[str, list[str]] = {}
    current: str | None = None
    for line in text.splitlines():
        m = _SECTION_RE.match(line)
        if m:
            current = m.group(1)
            sections.setdefault(current, [])
        elif line.startswith("#"):
            raise FragmentError(f"{source}: only '### Section' headings "
                                f"are allowed, found {line!r}")
        elif current is None:
            if line.strip():
                raise FragmentError(f"{source}: text before the first "
                                    f"'### Section' heading: {line!r}")
        else:
            sections[current].append(line)
    for name, body in sections.items():
        _strip_blank_ends(body)
        if not body:
            raise FragmentError(f"{source}: section '{name}' is empty")
    if not sections:
        raise FragmentError(f"{source}: no '### Section' heading")
    return sections


def _strip_blank_ends(lines: list[str]) -> None:
    while lines and not lines[0].strip():
        lines.pop(0)
    while lines and not lines[-1].strip():
        lines.pop()


def merge(into: dict[str, list[str]], new: dict[str, list[str]]) -> None:
    for name, body in new.items():
        if name in into and into[name]:
            into[name].extend(body)
        else:
            into[name] = list(body)


def render(sections: dict[str, list[str]]) -> str:
    names = [n for n in SECTION_ORDER if n in sections]
    names += [n for n in sections if n not in SECTION_ORDER]
    return "\n\n".join(f"### {n}\n" + "\n".join(sections[n]) for n in names)


def collect(changelog_text: str, fragments: list[tuple[str, str]],
            version: str | None = None, today: _dt.date | None = None) -> str:
    """The changelog with the fragments ``(name, text)`` merged into
    "## Unreleased" (created at the top when missing); with ``version`` that
    section is then named after it."""
    lines = changelog_text.splitlines()
    start = next((i for i, ln in enumerate(lines)
                  if ln.strip() == UNRELEASED), None)
    if start is None:
        start = next((i for i, ln in enumerate(lines)
                      if ln.startswith("## ")), len(lines))
        lines[start:start] = [UNRELEASED, ""]
    end = next((i for i in range(start + 1, len(lines))
                if lines[i].startswith("## ")), len(lines))
    body = "\n".join(lines[start + 1:end])
    sections = parse_sections(body, "CHANGELOG.md, Unreleased") \
        if body.strip() else {}
    for name, text in fragments:
        merge(sections, parse_sections(text, name))
    heading = UNRELEASED
    if version:
        date = (today or _dt.date.today()).isoformat()
        heading = f"## {version.lstrip('v')} — {date}"
    block = [heading, "", *render(sections).splitlines(), ""]
    out = lines[:start] + block + lines[end:]
    return "\n".join(out).rstrip("\n") + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--collect", action="store_true",
                    help="write CHANGELOG.md and delete the fragments")
    ap.add_argument("--version", help="name the gathered section after this "
                    "version (with --collect)")
    args = ap.parse_args(argv)

    files = fragment_files()
    fragments = [(p.name, p.read_text(encoding="utf-8")) for p in files]
    try:
        new_text = collect(CHANGELOG.read_text(encoding="utf-8"), fragments,
                           args.version)
    except FragmentError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    if not args.collect:
        start = new_text.index(UNRELEASED if not args.version
                               else f"## {args.version.lstrip('v')}")
        end = new_text.find("\n## ", start + 1)
        print(new_text[start:end if end != -1 else None].rstrip())
        print(f"\n({len(files)} fragment(s); nothing written, "
              f"add --collect to write CHANGELOG.md)")
        return 0
    CHANGELOG.write_text(new_text, encoding="utf-8")
    for p in files:
        p.unlink()
    print(f"CHANGELOG.md updated from {len(files)} fragment(s), "
          f"which were deleted.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
