"""Experiments: one folder per experiment, kept up to date by the app.

Each recording opened is put in an experiment (or none: an isolated
recording). The experiment's folder then holds

    <folder>/
        experiment.json                       its name and date
        <subject> <sex>/                      one folder per mouse (the
                                              recording's own folder when it
                                              already lies in the experiment)
            <subject> <sex> - <file>.xlsx     one file per recording: the
            <subject> <sex> - <file>.pzfx     whole analysis (Excel, Prism)
            ... - segments <config> (stim t s).xlsx / .pzfx
                                              one per Compare segments
                                              comparison of this mouse
        <name> - group.xlsx                   every recording, whole signal
                                              (Whole, TimeCourse, Annotations,
                                              Events): the Group tab opens it
        <name> - segments <config>.xlsx       one per segmentation (the
                                              Compare segments windows), one
                                              recording per row, to compare
                                              an event between mice

rewritten each time a recording's session is saved (its own lines replace
the older ones). A mouse recorded twice (two conditions) has one file per
recording; whether its recordings are paired is decided in the Group tab.

The experiments known on this computer are listed in
~/.ecg_experiments.json (their folders; the name and date are in each
folder's experiment.json, so a folder copied from another computer can be
added with "Open a folder"). The experiment's name is the recording's
*Project* (Recording sheet), which the session keeps.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import re
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any, Iterable, Optional, Sequence

log = logging.getLogger("ecg")

REGISTRY_PATH: Path = Path.home() / ".ecg_experiments.json"
INFO_FILE = "experiment.json"
_BAD = re.compile(r'[<>:"/\\|?*\x00-\x1f]+')


@dataclass(frozen=True)
class Experiment:
    name: str
    date: str            # YYYY-MM-DD
    folder: str

    @property
    def label(self) -> str:
        return f"{self.name} ({self.date})" if self.date else self.name

    def mouse_dir(self, subject: str, sex: str, recording: str) -> Path:
        """The mouse's folder: the recording's own folder when it already
        lies in a sub-folder of the experiment (the raw data kept there),
        else <experiment>/<subject> <sex> (the file name without a subject)."""
        folder = Path(self.folder)
        try:
            parent = Path(str(recording or "")).resolve().parent
            if parent != folder.resolve() and folder.resolve() in parent.parents:
                return parent
        except (OSError, ValueError):
            pass
        who = " ".join(x for x in (str(subject or "").strip(), str(sex or "").strip()) if x)
        if not who:
            who = os.path.splitext(re.split(r"[\\/]", str(recording or ""))[-1])[0]
        return folder / safe_name(who)

    @property
    def group_path(self) -> Path:
        return Path(self.folder) / f"{safe_name(self.name)} - group.xlsx"

    def segments_path(self, config: str) -> Path:
        return Path(self.folder) / f"{safe_name(self.name)} - segments {safe_name(config)}.xlsx"

    def mouse_segments_stem(self, subject: str, sex: str, recording: str, config: str) -> str:
        return mouse_segments_stem(subject, sex, recording, config)

    def mouse_stem(self, subject: str, sex: str, recording: str) -> str:
        return mouse_stem(subject, sex, recording)


def mouse_stem(subject: str, sex: str, recording: str) -> str:
    """The name of a recording's result files: "<subject> <sex> - <file>"."""
    who = " ".join(x for x in (str(subject or "").strip(), str(sex or "").strip()) if x)
    base = re.split(r"[\\/]", str(recording or ""))[-1]     # a Windows path too
    stem = os.path.splitext(base)[0]
    return safe_name(f"{who} - {stem}" if who else stem)


def mouse_segments_stem(subject: str, sex: str, recording: str, config: str) -> str:
    """The name of the file of one comparison of the recording."""
    return safe_name(f"{mouse_stem(subject, sex, recording)} - segments {config}", max_len=120)


def comparison_tag(rows: "Sequence[tuple[str, float, float]]", stim: "Optional[float]") -> str:
    """Where a comparison sits in the recording, so two comparisons of the
    same segmentation (two stimulations of one recording) get two mouse
    files: "stim 1800 s", else the start of its first window ("from 1740 s")."""
    def _s(t: float) -> str:
        return f"{float(t):.1f}".rstrip("0").rstrip(".") + " s"
    if stim is not None:
        return f"stim {_s(stim)}"
    starts = [float(r[1]) for r in rows if r[1] is not None]
    return f"from {_s(min(starts))}" if starts else ""


def safe_name(text: str, max_len: int = 80) -> str:
    """*text* usable as a file name on Windows and macOS."""
    out = _BAD.sub(" ", str(text or "")).strip().strip(".")
    out = re.sub(r"\s+", " ", out)
    if len(out) > max_len:
        # Two long names that share their beginning must not end up as the
        # same file: a short hash of the whole name keeps them apart.
        tag = hashlib.sha256(out.encode("utf-8")).hexdigest()[:8]
        out = f"{out[:max_len - 9].rstrip()} {tag}"
    return out or "untitled"


def today() -> str:
    return date.today().isoformat()


def folder_name(name: str, day: str) -> str:
    """The folder of a new experiment: "<date> <name>" (sorted by date)."""
    return safe_name(f"{day} {name}" if day else name)


# ── the registry (~/.ecg_experiments.json) ──────────────────────────────

def _read_registry(path: "Optional[Path]" = None) -> dict:
    p = Path(path) if path is not None else REGISTRY_PATH
    try:
        d = json.loads(p.read_text(encoding="utf-8"))
        return d if isinstance(d, dict) else {}
    except FileNotFoundError:
        return {}
    except Exception as exc:
        log.warning("experiments list not read (%s)", exc)
        return {}


def _write_registry(d: dict, path: "Optional[Path]" = None) -> None:
    p = Path(path) if path is not None else REGISTRY_PATH
    try:
        p.write_text(json.dumps(d, indent=1), encoding="utf-8")
    except OSError as exc:
        log.warning("experiments list not saved (%s)", exc)


def read_folder(folder: "str | Path") -> "Optional[Experiment]":
    """The experiment of *folder* (its experiment.json), None when it has none."""
    try:
        d = json.loads((Path(folder) / INFO_FILE).read_text(encoding="utf-8"))
        name = str(d.get("name") or "").strip()
        if not name:
            return None
        return Experiment(name, str(d.get("date") or ""), str(Path(folder)))
    except (OSError, ValueError, AttributeError):
        return None


def known(path: "Optional[Path]" = None) -> "list[Experiment]":
    """The experiments of this computer whose folder is still there, the
    last used first."""
    d = _read_registry(path)
    out, seen = [], set()
    for folder in d.get("folders", []):
        exp = read_folder(folder)
        if exp is not None and exp.folder not in seen:
            seen.add(exp.folder)
            out.append(exp)
    return out


def remember(exp: Experiment, path: "Optional[Path]" = None) -> None:
    """Put *exp* first in the list (the last used)."""
    d = _read_registry(path)
    folders = [f for f in d.get("folders", []) if os.path.normcase(str(f))
               != os.path.normcase(exp.folder)]
    d["folders"] = [exp.folder] + folders
    _write_registry(d, path)


def last_parent(path: "Optional[Path]" = None) -> str:
    return str(_read_registry(path).get("parent") or "")


def create(name: str, day: str, parent: "str | Path",
           path: "Optional[Path]" = None) -> Experiment:
    """A new experiment in a folder of its own under *parent* (an existing
    folder of that name that is not an experiment is taken over)."""
    name = str(name or "").strip()
    if not name:
        raise ValueError("Give the experiment a name.")
    folder = Path(parent) / folder_name(name, day)
    have = read_folder(folder)
    if have is not None and have.name != name:
        raise ValueError(f"{folder} already holds the experiment “{have.name}”.")
    folder.mkdir(parents=True, exist_ok=True)
    (folder / INFO_FILE).write_text(json.dumps({"name": name, "date": day}, indent=1),
                                    encoding="utf-8")
    exp = Experiment(name, day, str(folder))
    d = _read_registry(path)
    d["parent"] = str(Path(parent))
    _write_registry(d, path)
    remember(exp, path)
    return exp


def adopt(folder: "str | Path", path: "Optional[Path]" = None) -> Experiment:
    """*folder* as an experiment: its own when it has an experiment.json,
    else made one, named after the folder ("2026-12-16 Opto" → "Opto",
    dated 2026-12-16). The folder's files are left as they are."""
    folder = Path(folder)
    exp = read_folder(folder)
    if exp is None:
        m = re.match(r"^(\d{4}-\d{2}-\d{2})[ _-]+(.+)$", folder.name)
        name, day = (m.group(2), m.group(1)) if m else (folder.name, "")
        (folder / INFO_FILE).write_text(json.dumps({"name": name, "date": day}, indent=1),
                                        encoding="utf-8")
        exp = Experiment(name, day, str(folder))
    remember(exp, path)
    return exp


def containing(recording: str, path: "Optional[Path]" = None) -> "Optional[Experiment]":
    """The known experiment whose folder holds *recording* (in a mouse
    folder or deeper), None when none does."""
    try:
        rec = Path(str(recording or "")).resolve()
    except (OSError, ValueError):
        return None
    for exp in known(path):
        try:
            if Path(exp.folder).resolve() in rec.parents:
                return exp
        except (OSError, ValueError):
            continue
    return None


def find(name: str, path: "Optional[Path]" = None) -> "Optional[Experiment]":
    """The known experiment called *name* (the recording's Project), the
    last used when several are."""
    name = str(name or "").strip()
    if not name:
        return None
    for exp in known(path):
        if exp.name.strip().casefold() == name.casefold():
            return exp
    return None


# ── which segmentation ──────────────────────────────────────────────────

def segmentation_name(rows: "Sequence[Sequence[Any]]", stim: "Optional[float]",
                      configs: "Iterable[Any]" = (), tol: float = 0.05) -> str:
    """The name of the segmentation of *rows* ((label, from, to) in s): the
    saved configuration (Compare segments) these rows are, placed at *stim*;
    else the segment labels joined ("Pre - Stim - Post")."""
    want = [(str(r[0]).strip(), float(r[1]), float(r[2])) for r in rows]
    if stim is not None:
        for cfg in configs:
            wins = list(getattr(cfg, "windows", ()) or ())
            if len(wins) != len(want) or any(getattr(w, "ref", "start") != "start" for w in wins):
                continue
            if all(w.label.strip() == lab and abs(stim + w.lo - lo) <= tol
                   and abs(stim + w.hi - hi) <= tol for w, (lab, lo, hi) in zip(wins, want)):
                return str(cfg.name)
    return " - ".join(lab for lab, _lo, _hi in want) or "segments"


# ── writing the experiment's files for one recording ────────────────────

def group_lines(lines: "dict") -> "tuple[dict, Optional[Any]]":
    """(the lines of the experiment's group file, the segments' lines): the
    group file holds the whole signal; the segments go to the file of their
    segmentation."""
    from ecg.io import group_data as gd
    seg = lines.get(gd.SHEET_SEGMENTS)
    whole = {k: v for k, v in lines.items() if k != gd.SHEET_SEGMENTS}
    return whole, seg


def write_tables(exp: Experiment, subject: str, sex: str, recording: str, lines: "dict",
                 segmentation: "Optional[str]") -> "list[str]":
    """Add the recording to the experiment's group file and, with a
    comparison, to its segmentation's file. Returns the files written."""
    from ecg.io import group_data as gd
    written = []
    whole, seg = group_lines(lines)
    if any(v is not None and len(v) for k, v in whole.items()
           if k in (gd.SHEET_WHOLE, gd.SHEET_TIME, gd.SHEET_EVENTS)):
        gd.add_recording(str(exp.group_path), subject, sex, recording, whole)
        written.append(str(exp.group_path))
    if seg is not None and len(seg) and segmentation:
        p = exp.segments_path(segmentation)
        gd.add_recording(str(p), subject, sex, recording, {gd.SHEET_SEGMENTS: seg})
        written.append(str(p))
    for xlsx in list(written):          # the same tables for Prism
        try:
            out = write_prism_of(xlsx)
        except Exception as exc:        # the Excel file is written all the same
            log.warning("experiment: Prism file of %s not written: %s", xlsx, exc)
            continue
        if out:
            written.append(out)
    return written


def _grouping(animals: "Any") -> str:
    """Group when every animal used has one, else no groups (all together)."""
    from ecg.io import group_compare as gc
    try:
        used = animals[[bool(u) for u in animals.get("use", [True] * len(animals))]]
        groups = [str(g or "").strip() for g in used.get("group", [])]
    except Exception:
        return gc.BY_NONE
    return gc.BY_GROUP if groups and all(groups) else gc.BY_NONE


def prism_tables(xlsx: str) -> "list[tuple]":
    """The Prism tables of a group or segmentation file: per metric, one
    table of the animals (per group when the Animals sheet gives every
    animal a group). Whole recording: one column per group; segments: one
    row per animal, one column per segment, in the table's order. No row
    is left out (the checks of the Group tab are for its tests)."""
    from ecg.io import group_compare as gc
    from ecg.io import group_data as gd
    from ecg.io.group_stats import segment_tags
    sheets = gd.read_sheets(xlsx)
    animals = gd.animals_frame(sheets)
    by = _grouping(animals)
    tables: "list[tuple]" = []
    whole = sheets.get(gd.SHEET_WHOLE)
    if whole is not None and len(whole):
        tables += gc.analyse_whole(sheets, animals, by, metrics="all").prism
    seg = sheets.get(gd.SHEET_SEGMENTS)
    if seg is not None and len(seg):
        tags = segment_tags(seg.reset_index(drop=True))
        if len(tags) >= 2:
            tables += gc.analyse_segments_vs_reference(sheets, animals, by, tags[0],
                                                       metrics="all", leave_out=False).prism
    return tables


def write_prism_of(xlsx: str) -> "Optional[str]":
    """*xlsx*'s Prism file beside it (same name, .pzfx); None without tables."""
    from ecg.io.prism_template import write_metric_pzfx
    from ecg.io.safe_write import replacing
    tables = prism_tables(xlsx)
    if not tables:
        return None
    out = str(Path(xlsx).with_suffix(".pzfx"))
    with replacing(out) as tmp:
        write_metric_pzfx(tables, tmp, notes=[("Table", Path(xlsx).name),
                                              ("Written", today())])
    return out


def files_of(exp: Experiment) -> "dict[str, list[str]]":
    """The experiment's files: mice (in the mouse folders), group, segmentations."""
    folder = Path(exp.folder)
    mice = sorted(str(p) for p in folder.glob("*/*.xlsx"))
    segs = sorted(str(p) for p in folder.glob(f"{safe_name(exp.name)} - segments *.xlsx"))
    group = [str(exp.group_path)] if exp.group_path.exists() else []
    return {"mice": mice, "group": group, "segments": segs}
