# -*- coding: utf-8 -*-
"""
ecg.io.segment_import
---------------------
A Compare segments result saved as Excel (segment_export.write_xlsx, or the
"Seg …" sheets of the main export) read back as the Group-sheet line of its
recording (ecg.io.group_table.group_row's columns), so that the Group tab can
be filled from the comparison files of each mouse.

The windows of the files are checked against each other (and against the
segments already in the group table): the same segments, in the same order,
of the same length and the same distance apart (the windows of a
configuration placed at each mouse's stim start at other times, but keep
these). What differs is said, file by file; nothing is refused.

Nothing here may import from ecg.ui.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any, Optional, Sequence

import numpy as np
import pandas as pd

from ecg.io.subject_name import normalise_sex, subject_from_filename

# Windows that differ by less than this (s) are the same.
WINDOW_TOL_S = 1.0

_PREFIXES = ("", "Seg ")


@dataclass
class SegmentFile:
    """One comparison file read back."""
    path: str
    subject: str
    sex: str
    file: str                                   # the recording's file name
    template: str
    row: dict                                   # the Group-sheet line
    windows: "list[tuple[str, float, float]]"   # (segment, start, end)
    notes: "list[str]" = field(default_factory=list)

    @property
    def line(self) -> "pd.DataFrame":
        return pd.DataFrame([self.row])


def _num(v: Any) -> "Optional[float]":
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if np.isfinite(f) else None


def _text(v: Any) -> str:
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return ""
    s = str(v).strip()
    return "" if s in ("—", "nan") else s


def _sheets(path: str) -> "tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]":
    """(Comparison, Quality, Summary) of the file, with or without the
    main export's "Seg " prefix. ValueError when it holds no comparison."""
    try:
        names = pd.ExcelFile(path).sheet_names
    except Exception as exc:
        raise ValueError(f"not an Excel workbook ({exc})") from None
    for pre in _PREFIXES:
        want = [f"{pre}Comparison", f"{pre}Quality", f"{pre}Summary"]
        if all(n in names for n in want):
            got = pd.read_excel(path, sheet_name=want)
            return got[want[0]], got[want[1]], got[want[2]]
    if {"Animals", "Group"} & set(names):
        raise ValueError("a group table, not the comparison of one mouse: "
                         "open it with Open Excel…")
    raise ValueError("no Compare segments result in it (Comparison, Quality and "
                     "Summary sheets): export it from Compare segments, Excel…")


def read_segment_file(path: str) -> SegmentFile:
    """The Group-sheet line of the comparison saved in *path*."""
    comp, qual, summ = _sheets(path)
    items = {}
    if {"Item", "Value"} <= set(summ.columns):
        items = {_text(k): _text(v) for k, v in zip(summ["Item"], summ["Value"])}
    if "Segment" not in qual.columns or "Metric" not in comp.columns:
        raise ValueError("its Quality or Comparison sheet is not that of Compare segments")
    tags = [_text(t) for t in qual["Segment"]]
    if not tags or any(not t for t in tags):
        raise ValueError("no segment in its Quality sheet")
    missing = [t for t in tags if t not in comp.columns]
    if missing:
        raise ValueError(f"segment {', '.join(missing)} has no column in the Comparison sheet")

    rec_file = items.get("File", "")
    subject = items.get("Subject", "")
    guess_subject, guess_sex = subject_from_filename(rec_file or path)
    subject = subject or (guess_subject or os.path.splitext(os.path.basename(path))[0])
    sex = normalise_sex(guess_sex or "")
    rec_file = rec_file or os.path.basename(path)
    template = items.get("Template", "")

    row: "dict[str, Any]" = {"subject": subject, "sex": sex, "file": rec_file,
                             "template": template}
    windows = []
    for i, (tag, (_, q)) in enumerate(zip(tags, qual.iterrows())):
        lo, hi = _num(q.get("Start (s)")), _num(q.get("End (s)"))
        windows.append((tag, lo if lo is not None else float("nan"),
                        hi if hi is not None else float("nan")))
        row[f"start (s) {tag}"] = lo
        row[f"end (s) {tag}"] = hi
        row[f"valid RR (%) {tag}"] = _num(q.get("Valid RR (% of window)"))
        row[f"Poincaré pairs (n) {tag}"] = _num(q.get("Poincaré pairs"))
        row[f"abrupt RR jumps (n) {tag}"] = _num(q.get("Abrupt RR jumps"))
        row[f"QC {tag}"] = _text(q.get("QC")) or "ok"
        row[f"label {tag}"] = tag
        row[f"index {tag}"] = i + 1
    for _, m in comp.iterrows():
        name = _text(m.get("Metric"))
        if not name:
            continue
        for tag in tags:
            row[f"{name} {tag}"] = _num(m.get(tag))
    return SegmentFile(path=path, subject=subject, sex=sex, file=rec_file,
                       template=template, row=row, windows=windows)


def table_windows(seg: "Optional[pd.DataFrame]") -> "list[tuple[str, float, float]]":
    """The segments of a group table's Group sheet, as the first row that
    has them all gives them: (segment, start, end), in their order."""
    if seg is None or not len(seg):
        return []
    tags = [str(c)[len("start (s) "):] for c in seg.columns if str(c).startswith("start (s) ")]
    if not tags:
        return []

    def order(t: str) -> float:
        v = pd.to_numeric(seg.get(f"index {t}"), errors="coerce") if f"index {t}" in seg else None
        return float(np.nanmin(v)) if v is not None and np.isfinite(v).any() else float("inf")
    tags = sorted(tags, key=lambda t: (order(t), tags.index(t)))
    for _, r in seg.iterrows():
        w = [(t, _num(r.get(f"start (s) {t}")), _num(r.get(f"end (s) {t}"))) for t in tags]
        if all(lo is not None and hi is not None for _t, lo, hi in w):
            return [(t, float(lo), float(hi)) for t, lo, hi in w]     # type: ignore[arg-type]
    return []


def _norm(tag: str) -> str:
    return " ".join(str(tag).split()).casefold()


def window_notes(mine: "Sequence[tuple[str, float, float]]",
                 ref: "Sequence[tuple[str, float, float]]", ref_name: str) -> "list[str]":
    """How the windows *mine* differ from *ref* (those of *ref_name*): other
    segments or order, another length, another distance from the first
    segment. [] when they agree within WINDOW_TOL_S."""
    if not ref:
        return []
    a, b = [_norm(t) for t, _lo, _hi in mine], [_norm(t) for t, _lo, _hi in ref]
    if a != b:
        return [f"segments {', '.join(t for t, _l, _h in mine)}, not "
                f"{', '.join(t for t, _l, _h in ref)} as in {ref_name}"]
    notes = []
    for (tag, lo, hi), (_t, rlo, rhi) in zip(mine, ref):
        if not np.isfinite(lo) or not np.isfinite(hi):
            notes.append(f"{tag}: no window")
        elif abs((hi - lo) - (rhi - rlo)) > WINDOW_TOL_S:
            notes.append(f"{tag} lasts {hi - lo:g} s, {rhi - rlo:g} s in {ref_name}")
    lo0, rlo0 = mine[0][1], ref[0][1]
    for (tag, lo, _hi), (_t, rlo, _rhi) in list(zip(mine, ref))[1:]:
        if np.isfinite(lo) and np.isfinite(lo0) and abs((lo - lo0) - (rlo - rlo0)) > WINDOW_TOL_S:
            notes.append(f"{tag} starts {lo - lo0:g} s after {mine[0][0]}, "
                         f"{rlo - rlo0:g} s in {ref_name}")
    return notes


def read_segment_files(paths: "Sequence[str]", table_seg: "Optional[pd.DataFrame]" = None
                       ) -> "tuple[list[SegmentFile], list[str]]":
    """Every comparison file of *paths* read back, its windows checked
    against the segments already in the table (*table_seg*, its Group
    sheet), else against the first file read: (files read, each with its
    notes; the files left out, with why)."""
    files: "list[SegmentFile]" = []
    left: "list[str]" = []
    for p in paths:
        try:
            files.append(read_segment_file(p))
        except Exception as exc:
            left.append(f"{os.path.basename(p)}: {exc}")
    ref = table_windows(table_seg)
    ref_name = "the group table"
    if not ref and files:
        ref, ref_name = files[0].windows, os.path.basename(files[0].path)
    for f in files:
        f.notes = window_notes(f.windows, ref, ref_name)
        if f.template and table_seg is not None and "template" in table_seg and len(table_seg):
            used = {_text(t) for t in table_seg["template"]} - {""}
            if used and f.template not in used:
                f.notes.append(f"configuration '{f.template}', not "
                               f"{', '.join(sorted(used))} as in the group table")
    return files, left
