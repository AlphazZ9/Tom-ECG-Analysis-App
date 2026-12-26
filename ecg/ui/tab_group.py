# -*- coding: utf-8 -*-
"""
ecg.ui.tab_group
----------------
ECGApp Group tab: the animals of one experiment, from a group table
(ecg.io.group_data), compared without groups, by their free group or by sex,
on their Pre/Post segments, their time course aligned on an annotation, their
whole recording or their event-locked results; the figure, the results table
and the exports (statistics workbook, figure, GraphPad Prism new file or
template). Independent of the recording open, except Add open recording,
which writes it to the table.
Mixin of ECGApp (see ecg/ui/app.py).
"""
from __future__ import annotations

import logging
import math
import os
import re
import tkinter as tk
from tkinter import filedialog, messagebox
from typing import TYPE_CHECKING, Any, Optional

import customtkinter as ctk  # type: ignore[import-untyped]
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.figure import Figure

from ecg.core.models import MouseECG
from ecg.io import group_compare as gc
from ecg.io import group_conditions as gcond
from ecg.io import group_data as gd
from ecg.io.prism_template import (
    PrismTemplateError, fill_template, grouped_notes, write_metric_pzfx,
)
from ecg.io.subject_name import normalise_sex
from ecg.ui.group_tab_figure import draw_group_tab_figure, figure_data
from ecg.ui.plots import CanvasSlot
from ecg.ui.tab_keys import TAB_GROUP
from ecg.ui.popover import help_button
from ecg.ui.widgets import FamilyCombo, PillGroup, autohide_scrollbar
from ecg.ui.theme import (
    BG, BORDER, BORDER2, CARD, GREEN, MUTED, ORANGE, RED, TEXT, THEME, BLUE, CARD_PAD,
    FONT_HINT, FONT_SECTION_HDR, FONT_SMALL, PAGE_GAP, PAGE_PAD_X, PAGE_PAD_Y, SPACE_M,
    SPACE_S, SPACE_XS, STRIP_BG, STRIP_EDGE, button_style, card_style, combo_style,
    input_style, publication_style,
)

# Mixin of ECGApp: `self: ECGApp` shows pyright the whole app surface, so a
# typo in self.xxx is reported. It is deliberately not a supertype of this
# class, which is the one check switched off here.
# pyright: reportGeneralTypeIssues=false
if TYPE_CHECKING:
    from ecg.ui.app import ECGApp

log = logging.getLogger("ecg")

ALL_EVENTS = "All events"
# The last group table opened, remembered per user (read at call time, so a
# test can point it elsewhere).
FIG_SIZE = (12.0, 4.6)


def _file_tag(analysis: str) -> str:
    """A file-name-safe tag of an analysis name ('Pre/Post segments' ->
    'pre_post'): a '/' in the suggested name made the save fail."""
    return re.sub(r"[^a-z0-9]+", "_", analysis.split()[0].lower()).strip("_") or "group"


def recording_lines(results: "Optional[dict]", metric_rows: "Any", annotations: "Any",
                    event_rows: "Any", comparison: "Any" = None, sex: str = ""
                    ) -> "dict[str, Optional[pd.DataFrame]]":
    """The group-table lines of the recording open ({sheet: frame}): its
    whole-recording metrics and time course (after Analyze), annotations,
    event-locked results (the event registry) and, with *comparison* (a
    Compare segments result), its segments. A kind without data this time
    is left out, so the recording's lines from an earlier add stay (Add to
    group table from Compare segments without Analyze must not drop its
    whole-recording and time-course lines)."""
    from ecg.core.analysis import rr_timeseries
    from ecg.io.group_table import group_row
    out: "dict[str, Optional[pd.DataFrame]]" = {}
    whole = gd.whole_frame(metric_rows or [])
    if len(whole):
        out[gd.SHEET_WHOLE] = whole
    an = gd.annotations_frame(annotations or [])
    ts = rr_timeseries(results) if results else None
    # Fine bins laid out on each named annotation too (an unnamed one cannot
    # be chosen as the Time 0): a time course aligned on any of them has
    # exact bin edges.
    named = an.loc[an["label"].astype(str).str.strip() != "", "t_start"].tolist()
    tc = (gd.time_frame(ts["Time_s"], ts["RR_ms"], ts["valid"], anchors=named)
          if ts is not None and len(ts) else None)
    if tc is not None and len(tc):
        out[gd.SHEET_TIME] = tc
    # With a new time course its annotations are written too, even none: the
    # old ones (deleted since) must not stay as a Time 0 its grids miss.
    if len(an) or gd.SHEET_TIME in out:
        out[gd.SHEET_ANNOT] = an
    ev = gd.events_frame(event_rows or [])
    if len(ev):
        out[gd.SHEET_EVENTS] = ev
    if comparison is not None:
        row = group_row(comparison.subject, comparison.filepath, comparison.segs,
                        comparison.metrics, template=comparison.template,
                        flags=comparison.flags, sex=sex)
        for k in ("subject", "file"):
            row.pop(k, None)
        out[gd.SHEET_SEGMENTS] = pd.DataFrame([row])
    return out


def breathing_rows(app: "Any") -> "list[Any]":
    """The whole-recording Breathing metrics of the recording open (the
    breaths of the Breathing tab, found on the current peaks, without the
    breaths in noise there) and the heart with the breathing (RSA, lag), as
    metric-table rows (label, unit, value); none without breaths."""
    from types import SimpleNamespace
    from ecg.experimental import breath_hr as bh
    from ecg.experimental import respiration as resp
    from ecg.io.breathing_export import rr_options
    an = getattr(app, "analysis", None)
    res = getattr(an, "breathing", None)
    rp = getattr(getattr(app, "detection", None), "rpeaks_ok", None)
    if res is None or rp is None or getattr(an, "breathing_basis", None) != resp.peaks_basis(rp):
        return []
    review = resp.exclusions(an)
    vals = resp.breath_metrics(res, review=review)
    try:
        vals.update(bh.coupling_metrics(bh.coupling(res, rp, float(app.signal.fs), review,
                                                     **rr_options(app))))
    except Exception as exc:                 # a coupling failure keeps the rest
        log.debug("group table: breathing coupling: %s", exc)
    return [SimpleNamespace(key=k, label=n, unit=u, value=vals.get(k))
            for k, n, u in [*resp.BREATH_METRICS, *bh.COUPLING_METRICS]
            if k != "br_excluded"]


DEFAULT_BANDS = (MouseECG.VLF, MouseECG.LF, MouseECG.HF)


def session_segment_row(state: dict, results: dict, subject: str, filepath: str, sex: str,
                        segments: "Any" = None, bands: "Any" = DEFAULT_BANDS
                        ) -> "tuple[Optional[pd.DataFrame], str, list[str]]":
    """The Group-sheet line of a saved session's segments, computed on its
    beats (group_sessions): (line or None, where the windows come from or
    why there are none, notes). *segments*: None = the session's own
    Compare segments rows (group_sessions.AS_SAVED), else a configuration
    (SegmentTemplate) placed at the session's stim."""
    from types import SimpleNamespace
    from ecg.io import group_sessions as gs
    from ecg.ui.compare_segments import CompareSegmentsMixin, segment_interval_metrics
    got = gs.session_windows(state, None if segments in (None, gs.AS_SAVED) else segments)
    if isinstance(got, str):
        return None, got, []
    windows, how = got
    cmp = gs.session_comparison(results, state.get("fs"), windows,
                                gs.session_bands(results, bands), gs.session_block_s(state))
    if isinstance(cmp, str):
        return None, cmp, []
    segs, flags, notes = cmp
    name = getattr(segments, "name", "") if segments not in (None, gs.AS_SAVED) else ""
    res = SimpleNamespace(subject=subject, filepath=filepath, segs=segs,
                          metrics=list(CompareSegmentsMixin._SEGMENT_TABLE_METRICS)
                          + segment_interval_metrics(),
                          template=name, flags=flags)
    line = recording_lines(None, [], None, None, comparison=res, sex=sex)[gd.SHEET_SEGMENTS]
    return line, f"{len(segs)} segment{'s' if len(segs) != 1 else ''}: {how}", notes


def session_lines(filepath: str, segments: "Any" = None, bands: "Any" = DEFAULT_BANDS,
                  review: "Optional[list]" = None) -> "tuple[str, str, dict] | str":
    """(subject, sex, {sheet: lines}) of a recording's saved session: its
    whole-recording metrics and time course (its results), annotations and
    event-locked results (the registry), without reopening the file, and
    its segments (session_segment_row: its own Compare segments rows, or
    the configuration *segments* at its stim). A reason (text) when the
    session cannot be used. *review* gets one dict per recording read
    (subject, file, segments: what was done, notes)."""
    from ecg.core.metric_table import build_metric_table
    from ecg.io import db
    from ecg.io.loaders import _deserialise_results
    from ecg.io.session import load_session
    if not os.path.exists(filepath):
        return "file not found"
    state = load_session(filepath)
    if not state:
        return "no saved session (or the file changed since)"
    raw = state.get("results")
    results = _deserialise_results(raw) if raw else None
    if not results:
        return "session saved before Analyze"
    window = state.get("analysed_window")
    try:
        rows = list(build_metric_table(
            results, artifact_report=state.get("artifact_report"),
            window=tuple(window) if window else None).rows)
    except Exception as exc:              # a module of an older session: the rest still goes
        log.warning("group import: metric table of %s: %s", filepath, exc)
        rows = []
    events = db.list_event_rows(filepath=filepath, valid_only=False)
    fields = state.get("recording_fields") or {}
    subject = str(fields.get("subject") or "").strip() or \
        os.path.splitext(os.path.basename(filepath))[0]
    sex = normalise_sex(fields.get("sex") or "")
    lines = recording_lines(results, rows, state.get("annotations"), events)
    try:
        seg_line, seg_how, seg_notes = session_segment_row(
            state, results, subject, filepath, sex, segments, bands)
    except Exception as exc:              # the other lines still go
        log.warning("group import: segments of %s: %s", filepath, exc)
        seg_line, seg_how, seg_notes = None, f"segments not computed ({exc})", []
    if seg_line is not None:
        lines[gd.SHEET_SEGMENTS] = seg_line
    if review is not None:
        review.append({"subject": subject, "file": os.path.basename(filepath),
                       "segments": seg_how, "ok": seg_line is not None, "notes": seg_notes})
    return subject, sex, lines


def project_items(project: str, segments: "Any" = None, bands: "Any" = DEFAULT_BANDS,
                  review: "Optional[list]" = None) -> "tuple[list, list[str], list[str]]":
    """The group-table lines of every saved recording of *project*: (items
    (subject, sex, file, lines), the subjects found, the recordings left out
    with why). *segments*, *bands*, *review*: session_lines."""
    from ecg.io import db
    paths = [str(rec.get("filepath") or "") for rec in db.project_recordings(project)]
    return recordings_items(paths, segments, bands, review)


def recordings_items(paths: "list[str]", segments: "Any" = None,
                     bands: "Any" = DEFAULT_BANDS, review: "Optional[list]" = None
                     ) -> "tuple[list, list[str], list[str]]":
    """project_items for the saved sessions of the recordings *paths*,
    whatever their experiment (Choose recordings…)."""
    items: "list" = []
    added: "list[str]" = []
    skipped: "list[str]" = []
    for fp in paths:
        got = session_lines(fp, segments, bands, review)
        name = os.path.basename(fp)
        if isinstance(got, str):
            skipped.append(f"{name}: {got}")
            continue
        subject, sex, lines = got
        items.append((subject, sex, fp, lines))
        added.append(subject)
    return items, added, skipped


def project_sheets(project: str, segments: "Any" = None, bands: "Any" = DEFAULT_BANDS,
                   review: "Optional[list]" = None) -> "tuple[dict, list[str], list[str]]":
    """A group table held in memory, made from the saved sessions of
    *project* (no Excel file): (sheets, subjects, left out)."""
    items, added, skipped = project_items(project, segments, bands, review)
    sheets: "dict" = {}
    for subject, sex, fp, lines in items:
        gd.add_to_sheets(sheets, subject, sex, fp, lines)
    return sheets, added, skipped


def import_project(path: str, project: str, segments: "Any" = None,
                   bands: "Any" = DEFAULT_BANDS, review: "Optional[list]" = None
                   ) -> "tuple[int, list[str], list[str]]":
    """Add every saved recording of *project* to the group table at *path*,
    written once. Returns (animals in the table, the recordings added, the
    ones left out with why)."""
    items, added, skipped = project_items(project, segments, bands, review)
    if not items:
        return 0, added, skipped
    n, _replaced = gd.add_recordings(path, items)
    return n, added, skipped


def ask_project(parent: "Any", names: "list[str]",
                configs: "Optional[list[str]]" = None) -> "Any":
    """The project to import, chosen in a small dialog: its name, or with
    *configs* (the Compare segments configurations) (name, segments choice:
    group_sessions.AS_SAVED or a configuration's name). None when cancelled."""
    from ecg.io.group_sessions import AS_SAVED
    win = ctk.CTkToplevel(parent)
    win.title("Group from an experiment")
    win.transient(parent.winfo_toplevel())
    chosen: "list[Optional[str]]" = [None]
    ctk.CTkLabel(win, text="Every saved session of the experiment (one per recording) "
                           "makes the group (Save as Excel… keeps it as a file):", font=FONT_SMALL, text_color=MUTED,
                 wraplength=360, justify="left").pack(padx=16, pady=(16, 8), anchor="w")
    cb = ctk.CTkComboBox(win, width=360, values=names, state="readonly", **combo_style())
    cb.set(names[0])
    cb.pack(padx=16, pady=(0, 12))
    cb_seg = None
    if configs is not None:
        ctk.CTkLabel(win, text="Segments: each session's own Compare segments rows, or a "
                               "configuration placed at each session's stim (its annotation, "
                               "else its Stim at):", font=FONT_SMALL, text_color=MUTED,
                     wraplength=360, justify="left").pack(padx=16, pady=(0, 8), anchor="w")
        cb_seg = ctk.CTkComboBox(win, width=360, values=[AS_SAVED, *configs],
                                 state="readonly", **combo_style())
        cb_seg.set(AS_SAVED)
        cb_seg.pack(padx=16, pady=(0, 12))
    row = ctk.CTkFrame(win, fg_color="transparent")
    row.pack(fill="x", padx=16, pady=(0, 16))

    def _ok() -> None:
        chosen[0] = cb.get() if cb_seg is None else (cb.get(), cb_seg.get())
        win.destroy()
    ctk.CTkButton(row, text="Load", width=0, command=_ok,
                  **button_style("primary")).pack(side="right")
    ctk.CTkButton(row, text="Cancel", width=0, command=win.destroy,
                  **button_style("secondary")).pack(side="right", padx=(0, SPACE_S))
    win.grab_set()
    parent.wait_window(win)
    return chosen[0]


def recording_choice_text(rec: "dict") -> str:
    """One line of Choose recordings…: the file, its experiment, when saved."""
    name = os.path.basename(str(rec.get("filepath") or "")) or str(rec.get("stem") or "")
    project = str(rec.get("project_name") or "").strip()
    saved = str(rec.get("saved_at") or "")[:10]
    return "  ·  ".join(x for x in (name, project or "no experiment", saved and f"saved {saved}")
                        if x)


def ask_recordings(parent: "Any", recs: "list[dict]", configs: "list[str]") -> "Any":
    """The saved sessions to add, ticked one by one in a dialog (a filter
    narrows the list): (their file paths, segments choice: AS_SAVED or a
    configuration's name), or None when cancelled."""
    from ecg.io.group_sessions import AS_SAVED
    win = ctk.CTkToplevel(parent)
    win.title("Group: choose recordings")
    win.transient(parent.winfo_toplevel())
    chosen: "list[Any]" = [None]
    ctk.CTkLabel(win, text="Tick the recordings to compare: their saved sessions are read, "
                           "without opening the files.", font=FONT_SMALL, text_color=MUTED,
                 wraplength=520, justify="left").pack(padx=16, pady=(16, 8), anchor="w")
    top = ctk.CTkFrame(win, fg_color="transparent")
    top.pack(fill="x", padx=16, pady=(0, SPACE_S))
    ent = ctk.CTkEntry(top, width=260, placeholder_text="Filter (file or experiment)",
                       **input_style())
    ent.pack(side="left")
    lst = ctk.CTkScrollableFrame(win, width=520, height=300, fg_color="transparent")
    lst.pack(fill="both", expand=True, padx=16, pady=(0, SPACE_S))
    rows: "list[tuple[dict, tk.BooleanVar, Any]]" = []
    for rec in recs:
        var = tk.BooleanVar(master=win, value=False)
        chk = ctk.CTkCheckBox(lst, text=recording_choice_text(rec), variable=var,
                              font=FONT_SMALL, fg_color=BLUE)
        chk.pack(anchor="w", pady=1)
        rows.append((rec, var, chk))
    lbl_n = ctk.CTkLabel(top, text="", font=FONT_SMALL, text_color=MUTED)

    def _count(*_a: "Any") -> None:
        lbl_n.configure(text=f"{sum(v.get() for _r, v, _c in rows)} ticked")

    def _filter(*_a: "Any") -> None:
        q = ent.get().strip().casefold()
        for rec, _v, chk in rows:
            chk.pack_forget()
        for rec, _v, chk in rows:
            if not q or q in recording_choice_text(rec).casefold():
                chk.pack(anchor="w", pady=1)

    def _all(on: bool) -> None:
        q = ent.get().strip().casefold()
        for rec, var, _c in rows:
            if not q or q in recording_choice_text(rec).casefold():
                var.set(on)
        _count()
    for _r, var, _c in rows:
        var.trace_add("write", _count)
    ent.bind("<KeyRelease>", _filter)
    ctk.CTkButton(top, text="All shown", width=0, command=lambda: _all(True),
                  **button_style("secondary", height=24)).pack(side="left", padx=(SPACE_S, 0))
    ctk.CTkButton(top, text="None", width=0, command=lambda: _all(False),
                  **button_style("secondary", height=24)).pack(side="left", padx=(SPACE_S, 0))
    lbl_n.pack(side="left", padx=(SPACE_S, 0))
    _count()
    ctk.CTkLabel(win, text="Segments: each session's own Compare segments rows, or one "
                           "configuration placed at each session's stim (the same windows "
                           "for every mouse):", font=FONT_SMALL, text_color=MUTED,
                 wraplength=520, justify="left").pack(padx=16, pady=(0, 8), anchor="w")
    cb_seg = ctk.CTkComboBox(win, width=360, values=[AS_SAVED, *configs], state="readonly",
                             **combo_style())
    cb_seg.set(AS_SAVED)
    cb_seg.pack(padx=16, pady=(0, 12), anchor="w")
    row = ctk.CTkFrame(win, fg_color="transparent")
    row.pack(fill="x", padx=16, pady=(0, 16))

    def _ok() -> None:
        paths = [str(r.get("filepath") or "") for r, v, _c in rows if v.get()]
        if paths:
            chosen[0] = (paths, cb_seg.get())
        win.destroy()
    ctk.CTkButton(row, text="Add", width=0, command=_ok,
                  **button_style("primary")).pack(side="right")
    ctk.CTkButton(row, text="Cancel", width=0, command=win.destroy,
                  **button_style("secondary")).pack(side="right", padx=(0, SPACE_S))
    win.grab_set()
    parent.wait_window(win)
    return chosen[0]


def show_file_review(parent: "Any", title: str, files: "list[Any]",
                     left: "list[str]") -> "Any":
    """What Add segment files… did with each file: added (its windows
    checked against the table's), or left out and why."""
    review = [{"subject": f.subject, "file": os.path.basename(f.path),
               "segments": f"{len(f.windows)} segments: "
                           + ", ".join(t for t, _lo, _hi in f.windows),
               "ok": True, "notes": f.notes} for f in files]
    review += [{"subject": "—", "file": text.split(": ", 1)[0],
                "segments": text.split(": ", 1)[-1], "ok": False, "notes": []}
               for text in left]
    return show_session_review(parent, title, review)


def show_session_review(parent: "Any", project: str, review: "list[dict]") -> "Any":
    """What From an experiment… did with each recording: its segments
    (from where, or why none) and the notes (a window beyond the analysed
    beats), to check before the analysis."""
    win = ctk.CTkToplevel(parent)
    win.title(project if project.endswith("files") or project.startswith("Chosen")
              else f"{project}: segments from the saved sessions")
    win.transient(parent.winfo_toplevel())
    body = ctk.CTkScrollableFrame(win, width=720, height=min(420, 60 + 28 * len(review)),
                                  fg_color="transparent")
    body.pack(fill="both", expand=True, padx=12, pady=(12, 4))
    for c, head in enumerate(("Subject", "File", "Segments")):
        ctk.CTkLabel(body, text=head, font=FONT_SMALL, text_color=MUTED,
                     anchor="w").grid(row=0, column=c, sticky="w", padx=(0, SPACE_M))
    for i, r in enumerate(review, 1):
        text = r["segments"] + ("  ·  ⚠ " + "; ".join(r["notes"]) if r["notes"] else "")
        color = GREEN if r["ok"] and not r["notes"] else ORANGE
        for c, (val, col) in enumerate(((r["subject"], None), (r["file"], None),
                                        (("✓  " if r["ok"] else "⚠  ") + text, color))):
            ctk.CTkLabel(body, text=str(val), font=FONT_SMALL, anchor="w", justify="left",
                         wraplength=420 if c == 2 else 160,
                         **({"text_color": col} if col else {})).grid(
                row=i, column=c, sticky="w", padx=(0, SPACE_M), pady=1)
    ctk.CTkButton(win, text="OK", width=0, command=win.destroy,
                  **button_style("primary")).pack(anchor="e", padx=12, pady=(4, 12))
    return win


def _float(entry: "Any", default: float) -> float:
    try:
        v = float(str(entry.get()).replace(",", ".").replace("−", "-").strip())
    except (TypeError, ValueError):
        return default
    return v if math.isfinite(v) else default


def _bin_size(entry: "Any", default: float = 60.0) -> float:
    """The bin size (s) typed in *entry* (*default* when empty); a text that
    is not a number, or a size below the table's TC_BIN_S, is refused with a
    message (gc.analyse_time rounds the rest to a multiple of TC_BIN_S)."""
    text = str(entry.get()).replace(",", ".").replace("−", "-").strip()
    if not text:
        return default
    try:
        v = float(text)
    except ValueError:
        raise ValueError(f"Bins (s): “{text}” is not a number. Type a bin size in seconds, "
                         f"a multiple of {gd.TC_BIN_S:g} (e.g. 60).") from None
    if not math.isfinite(v) or v < gd.TC_BIN_S:
        raise ValueError(f"Bins (s): {text} s is not a bin size. It must be at least "
                         f"{gd.TC_BIN_S:g} s, a multiple of {gd.TC_BIN_S:g} (e.g. 60).")
    return v


# The views of the figure of One pair / All pairs on 3 segments or more.
FIG_PAIR = "Pair"
FIG_ALL_SEGMENTS = "All segments"

GROUP_INTRO = ("Group works on a group table, one row per recording: no recording needs "
               "to be open or analysed here. Start from an experiment (its saved sessions), "
               "from recordings you choose one by one, or from a group table saved before "
               "(Open Excel…); add the Compare segments files of each mouse if you wish. "
               "Save as Excel… keeps the table where you choose.")


def recording_open_name(app: "Any") -> str:
    """The file name of the recording open, or '' when none is."""
    sig = getattr(app, "signal", None)
    if sig is None or (getattr(sig, "raw", None) is None
                       and getattr(sig, "filtered", None) is None):
        return ""
    return os.path.basename(str(getattr(sig, "filepath", "") or ""))


def recording_line(name: str) -> str:
    """The intro's line on the recording open (Add open recording… needs one)."""
    if not name:
        return ("No recording open: none is needed. Add open recording… is for adding "
                "a recording you are analysing.")
    return (f"Recording open: {name}. Add open recording… writes its results to the table "
            f"(the table's other recordings need not be open).")


class TabGroupMixin:
    """ECGApp Group tab construction and handlers."""

    def _build_tab_group(self: ECGApp) -> None:
        page = self.tabs.tab(TAB_GROUP)
        page.grid_rowconfigure(0, weight=1)
        page.grid_columnconfigure(0, weight=1)
        holder = ctk.CTkScrollableFrame(page, fg_color=BG, corner_radius=0,
                                        scrollbar_button_color=BORDER,
                                        scrollbar_button_hover_color=BORDER2)
        holder.grid(row=0, column=0, sticky="nsew")
        autohide_scrollbar(holder)
        self._build_group_page(holder)

    def _refresh_group_recording(self: ECGApp) -> None:
        """A recording opened or closed while the Group tab is shown: its
        intro line and Add open recording… follow (a shell tick)."""
        name = recording_open_name(self)
        if name == getattr(self, "_grouptab_recording", None):
            return
        self._grouptab_recording = name
        on_open = getattr(self, "_grouptab_on_open", None)
        if on_open is not None:
            on_open()

    # ── the recording open → the group table ─────────────────────────────

    def _group_lines_of_open_recording(self: ECGApp, comparison: "Any" = None
                                       ) -> "tuple[str, str, str, dict]":
        """(subject, sex, file, {sheet: lines}) of the recording open."""
        from ecg.io import db
        sig = getattr(self, "signal", None)
        filepath = str(getattr(sig, "filepath", "") or "")
        ent = getattr(self, "ent_subject", None)
        subject = ent.get().strip() if ent is not None else ""
        ent_sex = getattr(self, "ent_sex", None)
        sex = normalise_sex(ent_sex.get()) if ent_sex is not None else ""
        analysis = getattr(self, "analysis", None)
        results = getattr(analysis, "results", None)
        rows = []
        if results:
            try:
                # The Breathing rows come from breathing_rows below.
                rows = [r for r in self.export_ctrl.metric_table().rows
                        if getattr(r, "module", None) != "breathing"]
            except Exception as exc:          # a stale module must not block the rest
                log.warning("group table: metric table: %s", exc)
        rows += breathing_rows(self)
        events = db.list_event_rows(filepath=filepath, valid_only=False) if filepath else []
        if comparison is None:
            cur = getattr(self, "_current_comparison", None)
            comparison = cur() if callable(cur) else None
        lines = recording_lines(results, rows, getattr(analysis, "annotations", None),
                                events, comparison, sex)
        # The subject the comparison was run under keys the row, as the
        # Compare segments group row always did (else the same file could
        # come in twice, under two subjects).
        cmp_subject = str(getattr(comparison, "subject", "") or "").strip()
        subject = cmp_subject or subject
        return subject or os.path.splitext(os.path.basename(filepath))[0], sex, filepath, lines

    def _add_open_recording_to_group_table(self: ECGApp, path: str,
                                           comparison: "Any" = None,
                                           sheets: "Optional[dict]" = None
                                           ) -> "tuple[int, bool, str]":
        """Write the recording open to the group table at *path* (or, with
        *sheets*, to that table held in memory). Returns (animals in the
        table, replaced, what was written)."""
        subject, sex, filepath, lines = self._group_lines_of_open_recording(comparison)
        if not filepath:
            raise ValueError("Open a recording first.")
        # An empty frame only clears older lines (no annotations any more).
        got = [k for k, v in lines.items() if v is not None and len(v)]
        if not any(k in got for k in (gd.SHEET_SEGMENTS, gd.SHEET_WHOLE, gd.SHEET_TIME,
                                      gd.SHEET_EVENTS)):
            raise ValueError("Nothing to add yet: run Analyze (whole recording and time "
                             "course), Compare segments or the event-locked analysis first.")
        if sheets is not None:
            replaced = gd.add_to_sheets(sheets, subject, sex, filepath, lines)
            n = len(sheets[gd.SHEET_ANIMALS])
        else:
            n, replaced = gd.add_recording(path, subject, sex, filepath, lines)
        names = {gd.SHEET_SEGMENTS: "segments", gd.SHEET_WHOLE: "whole recording",
                 gd.SHEET_TIME: "time course", gd.SHEET_EVENTS: "events",
                 gd.SHEET_ANNOT: "annotations"}
        what = ", ".join(names[k] for k in names if k in got)
        return n, replaced, f"{subject}: {what}"

    # ── the page ─────────────────────────────────────────────────────────

    def _build_group_page(self: ECGApp, win) -> None:
        """The Group tab's cards in *win*; its choices live in
        self._grouptab_state (they survive a rebuild)."""
        st = getattr(self, "_grouptab_state", None)
        if st is None:
            st = self._grouptab_state = {}
        for k, v in (("path", ""), ("name", ""), ("by", gc.BY_GROUP), ("analysis", gc.AN_SEGMENTS),
                     ("a", ""), ("b", ""), ("stim", ""), ("tc_metric", "HR"), ("bin", "60"),
                     ("from", "-10"), ("to", "30"), ("w0", "0"), ("w1", "5"), ("delta", True),
                     ("lines", False), ("all", False), ("pairs", gc.PAIRS_ONE), ("leave_out", True), ("pct", False),
                     ("event", ALL_EVENTS), ("ev_config", ""), ("fig_metric", ""),
                     ("fig_all", True)):
            st.setdefault(k, v)
        tip = getattr(self, "_bind_hover_tip", lambda *a, **k: None)
        data: "dict[str, Any]" = {"sheets": None, "animals": None, "res": None}

        def _card(title: str, first: bool = False) -> "tuple[ctk.CTkFrame, ctk.CTkFrame]":
            card = ctk.CTkFrame(win, **card_style())
            card.pack(fill="x", padx=PAGE_PAD_X, pady=(PAGE_PAD_Y if first else 0, PAGE_GAP))
            body = ctk.CTkFrame(card, fg_color="transparent")
            body.pack(fill="both", expand=True, padx=CARD_PAD, pady=(CARD_PAD - 4, CARD_PAD))
            hdr = ctk.CTkFrame(body, fg_color="transparent")
            hdr.pack(fill="x", pady=(0, SPACE_S))
            ctk.CTkLabel(hdr, text=title.upper(), font=FONT_SECTION_HDR,
                         text_color=MUTED).pack(side="left")
            return hdr, body

        # ── Across recordings: this tab needs no recording open ──
        intro = ctk.CTkFrame(win, fg_color=STRIP_BG, corner_radius=8, border_width=1,
                             border_color=STRIP_EDGE)
        intro.pack(fill="x", padx=PAGE_PAD_X, pady=(PAGE_PAD_Y, PAGE_GAP))
        ctk.CTkLabel(intro, text="ACROSS RECORDINGS", font=FONT_SECTION_HDR, text_color=MUTED,
                     anchor="w").pack(fill="x", padx=CARD_PAD, pady=(CARD_PAD - 4, 0))
        ctk.CTkLabel(intro, text=GROUP_INTRO, font=FONT_SMALL, text_color=TEXT, anchor="w",
                     justify="left", wraplength=900).pack(fill="x", padx=CARD_PAD,
                                                          pady=(SPACE_XS, 0))
        lbl_rec = ctk.CTkLabel(intro, text="", font=FONT_SMALL, text_color=MUTED, anchor="w",
                               justify="left")
        lbl_rec.pack(fill="x", padx=CARD_PAD, pady=(SPACE_XS, CARD_PAD - 4))

        # ── Group table ──
        _hdr, body = _card("Group table")
        # Three rows: where the group starts from, what is added to it, the
        # table itself (its file).
        rows_of: "dict[str, ctk.CTkFrame]" = {}
        for key, text in (("start", "Start from"), ("add", "Add to it"), ("table", "Table")):
            r = ctk.CTkFrame(body, fg_color="transparent")
            r.pack(fill="x", pady=(0, SPACE_XS))
            ctk.CTkLabel(r, text=text, font=FONT_SMALL, text_color=MUTED, width=72,
                         anchor="w").pack(side="left")
            rows_of[key] = r
        row = rows_of["table"]
        lbl_file = ctk.CTkLabel(row, text="No group table open", font=FONT_SMALL,
                                text_color=MUTED, anchor="w", justify="left")
        lbl_msg = ctk.CTkLabel(body, text="", font=FONT_SMALL, text_color=MUTED, anchor="w",
                               justify="left")
        lbl_msg.pack(fill="x", pady=(SPACE_XS, 0))

        def _say(text: str, color: str = MUTED) -> None:
            lbl_msg.configure(text=text, text_color=color)

        def _table_name() -> str:
            """The table's file name, or its project when held in memory."""
            if st["path"]:
                return os.path.basename(st["path"])
            return f"{st['name'] or 'group'} (not saved)"

        # ── Animals ──
        _hdr_an, an_body = _card("Animals")
        an_grid = ctk.CTkFrame(an_body, fg_color="transparent")
        an_grid.pack(fill="x")
        help_button(_hdr_an, "Animals",
                    "Group: type a name (Control, CNO…) or pick one.\n"
                    "Condition: when one animal is recorded several times (two drugs, two "
                    "days), the condition of each recording (DMX, NA…); By Condition pairs "
                    "them by animal.\n"
                    "Sex comes from the file name or the Recording sheet.\n"
                    "Unticked animals are left out of every analysis. Saved in the table.")

        btn_guess = ctk.CTkButton(_hdr_an, text="Conditions from file names", width=0,
                                  command=lambda: _guess_conditions(),
                                  **button_style("secondary", height=24))
        btn_guess.pack(side="right", padx=(0, SPACE_S))
        tip(btn_guess, "For an animal recorded several times, the words of each file name that "
                       "its other files do not have ('15 - STIM OPTO DMX' / '15 - STIM OPTO "
                       "NA': DMX, NA) become the Condition of that recording. Only empty "
                       "conditions are filled; check them, then choose By Condition.")

        # ── Compare ──
        _hdr_c, c_body = _card("Compare")
        r_by = ctk.CTkFrame(c_body, fg_color="transparent")
        r_by.pack(fill="x", pady=(0, SPACE_S))
        ctk.CTkLabel(r_by, text="By", font=FONT_SMALL, text_color=MUTED, width=64,
                     anchor="w").pack(side="left")
        # The pills of the other tabs (blue = chosen), not a grey segmented bar.
        seg_by = PillGroup(r_by, [*gc.BY_CHOICES, gcond.BY_CONDITION], command=lambda _v: _changed(),
                           compact=True)
        seg_by.set(st["by"])
        seg_by.pack(side="left")
        r_an = ctk.CTkFrame(c_body, fg_color="transparent")
        r_an.pack(fill="x", pady=(0, SPACE_S))
        ctk.CTkLabel(r_an, text="Analysis", font=FONT_SMALL, text_color=MUTED, width=64,
                     anchor="w").pack(side="left")
        seg_an = PillGroup(r_an, list(gc.ANALYSES), command=lambda _v: _analysis_changed(),
                           compact=True)
        seg_an.set(st["analysis"])
        seg_an.pack(side="left")
        opts = ctk.CTkFrame(c_body, fg_color="transparent")
        opts.pack(fill="x")

        def _lbl(parent, text: str) -> None:
            ctk.CTkLabel(parent, text=text, font=FONT_SMALL, text_color=MUTED).pack(
                side="left", padx=(0, SPACE_XS))

        def _entry(parent, key: str, width: int = 56) -> ctk.CTkEntry:
            e = ctk.CTkEntry(parent, width=width, **input_style())
            e.insert(0, str(st[key]))
            e.pack(side="left", padx=(0, SPACE_M))
            e.bind("<Return>", lambda _e: _changed())
            e.bind("<FocusOut>", lambda _e: _changed())
            return e

        def _check(parent, text: str, key: str) -> ctk.CTkCheckBox:
            c = ctk.CTkCheckBox(parent, text=text, font=FONT_SMALL, text_color=MUTED,
                                fg_color=BLUE, checkmark_color="white", border_color=BORDER2,
                                width=16, command=lambda: _changed())
            if st[key]:
                c.select()
            c.pack(side="left", padx=(0, SPACE_M))
            return c

        def _combo(parent, key: str, width: int = 150) -> ctk.CTkComboBox:
            c = ctk.CTkComboBox(parent, width=width, values=[""], state="readonly",
                                command=lambda _v: _changed(), **combo_style())
            c.pack(side="left", padx=(0, SPACE_M))
            return c

        # Pre/Post segments
        o_seg = ctk.CTkFrame(opts, fg_color="transparent")
        cb_pairs = ctk.CTkComboBox(o_seg, width=150, values=list(gc.PAIRS_CHOICES),
                                   state="readonly", command=lambda _v: _changed(),
                                   **combo_style())
        cb_pairs.set(st["pairs"] if st["pairs"] in gc.PAIRS_CHOICES else gc.PAIRS_ONE)
        cb_pairs.pack(side="left", padx=(0, SPACE_M))
        tip(cb_pairs, "One pair: the two segments chosen. All vs reference: every segment "
                      "against the reference chosen (Pre / Stim / Post: Stim vs Pre and Post vs "
                      "Pre), with the Friedman / RM ANOVA over all of them. All pairs: every "
                      "consecutive pair of segments of the table (B vs A, D vs C, F vs E: "
                      "Pre / Post 1, 5, 10 min), Holm within each pair; an odd last segment is "
                      "left out")
        lbl_cmp = ctk.CTkLabel(o_seg, text="Compare", font=FONT_SMALL, text_color=MUTED)
        lbl_cmp.pack(side="left", padx=(0, SPACE_XS))
        cb_a = _combo(o_seg, "a")
        lbl_vs = ctk.CTkLabel(o_seg, text="vs", font=FONT_SMALL, text_color=MUTED)
        lbl_vs.pack(side="left", padx=(0, SPACE_XS))
        cb_b = _combo(o_seg, "b")
        chk_pct = _check(o_seg, "Δ % of reference", "pct")
        tip(chk_pct, "All vs reference: each animal's change as a % of its own reference "
                     "segment, 100 × (segment − reference) / reference, for the comparisons, "
                     "the between-group tests, the figure and extra Prism tables. The "
                     "Friedman / RM ANOVA stay on the values")
        chk_leave = _check(o_seg, "Leave out rows to check", "leave_out")
        tip(chk_leave, "A row with a quality alert, a missing segment, a subject on several "
                       "rows, another template or another duration than the group's is left "
                       "out of the tests and the figure; it is listed under the results "
                       "either way")
        chk_all_seg = _check(o_seg, "All metrics", "all")
        # Time course
        o_tc = ctk.CTkFrame(opts, fg_color="transparent")
        _lbl(o_tc, "Time 0")
        cb_stim = _combo(o_tc, "stim", 170)
        _lbl(o_tc, "Metric")
        cb_tcm = ctk.CTkComboBox(o_tc, width=90, values=list(gd.TC_METRICS), state="readonly",
                                 command=lambda _v: _changed(), **combo_style())
        cb_tcm.set(st["tc_metric"])
        cb_tcm.pack(side="left", padx=(0, SPACE_M))
        _lbl(o_tc, "bins (s)")
        e_bin = _entry(o_tc, "bin", 50)
        _lbl(o_tc, "from")
        e_from = _entry(o_tc, "from", 50)
        _lbl(o_tc, "to")
        e_to = _entry(o_tc, "to", 50)
        _lbl(o_tc, "min · test window")
        e_w0 = _entry(o_tc, "w0", 44)
        _lbl(o_tc, "–")
        e_w1 = _entry(o_tc, "w1", 44)
        _lbl(o_tc, "min vs pre")
        chk_delta = _check(o_tc, "Δ from baseline", "delta")
        chk_lines = _check(o_tc, "Each animal", "lines")
        tip(e_bin, "Bin size in seconds, a multiple of 5 s (another size is rounded to one). "
                   "The bins start at the time 0, so none straddles it, and every multiple "
                   "of 5 s is exact")
        tip(chk_delta, "Each animal minus its own baseline: the mean of its bins before the "
                       "time 0 (from 'from' to 0). The test window value is the mean of its "
                       "bins in the window")
        # Whole recording
        o_wh = ctk.CTkFrame(opts, fg_color="transparent")
        chk_all_wh = _check(o_wh, "All metrics", "all")
        # Event-locked
        o_ev = ctk.CTkFrame(opts, fg_color="transparent")
        _lbl(o_ev, "Events")
        cb_ev = _combo(o_ev, "event", 170)
        _lbl(o_ev, "Configuration")
        cb_cfg = _combo(o_ev, "ev_config", 170)
        tip(cb_cfg, "The method and window the events were analysed with: one at a time, "
                    "the same event saved with two configurations is never counted twice")
        chk_all_ev = _check(o_ev, "All metrics", "all")
        frames = {gc.AN_SEGMENTS: o_seg, gc.AN_TIME: o_tc, gc.AN_WHOLE: o_wh, gc.AN_EVENTS: o_ev}

        # ── Figure ──
        hdr_f, f_body = _card("Figure")
        # Family first, then the metric: the list mixes HR, SD, power... metrics
        # (All metrics, Whole recording); a short list stays one drop-down.
        cb_fm = FamilyCombo(hdr_f, width=260, command=lambda _v: _draw(), flat_max=8)
        tip(cb_fm, "The metric drawn first; the metrics after it in the list follow on its "
                   "right, as many as the width holds (narrow panels, as in Prism)")
        # One pair / All pairs on 3 segments or more: the tested pair, or
        # every segment at once (group mean ± SEM of each, in order).
        seg_view = PillGroup(hdr_f, [FIG_PAIR, FIG_ALL_SEGMENTS],
                             command=lambda v: _fig_view(v), compact=True)
        seg_view.set(FIG_ALL_SEGMENTS if st["fig_all"] else FIG_PAIR)
        tip(seg_view, "With three segments or more: the pair the tests are on, or every "
                      "segment of the table at once (the group mean ± SEM of each, a thin "
                      "line per animal). The tests stay those of the pair(s).")
        plot_card = ctk.CTkFrame(f_body, fg_color=CARD, corner_radius=0, height=470)
        plot_card.pack(fill="x")
        plot_card.pack_propagate(False)
        slot = CanvasSlot(plot_card, FIG_SIZE[0], FIG_SIZE[1], toolbar=False,
                          placeholder="Open a group table", needs_recording=False)
        # Listed with the app's figures, so that a draw deferred while the tab
        # was hidden is made when it is shown (_flush_shown_slots).
        slots = getattr(self, "_slots", None)
        if isinstance(slots, dict):
            slots["group_tab"] = slot

        # ── Results ──
        hdr_r, r_body = _card("Results")
        _scale = THEME.font_scale
        _fsize = -int(round(12 * _scale))
        txt = tk.Text(r_body, bg=CARD, fg=TEXT, bd=0, highlightthickness=0, wrap="none",
                      font=(THEME.font_family, _fsize), height=2, cursor="arrow",
                      padx=SPACE_S, spacing1=3, spacing3=3)
        txt.tag_configure("head", font=(THEME.font_family, _fsize, "bold"), foreground=MUTED)
        txt.tag_configure("stripe", background=BG)
        txt.tag_configure("sig", foreground=GREEN)
        # A metric family's header, as in the Rhythm & HRV table.
        txt.tag_configure("family", font=(THEME.font_family, _fsize, "bold"), foreground=BLUE,
                          spacing1=SPACE_S)
        txt.configure(state="disabled")
        txt.pack(fill="x")
        lbl_notes = ctk.CTkLabel(r_body, text="", font=FONT_SMALL, text_color=ORANGE,
                                 anchor="w", justify="left")
        lbl_notes.pack(fill="x", pady=(SPACE_XS, 0))
        r_btns = ctk.CTkFrame(r_body, fg_color="transparent")
        r_btns.pack(fill="x", pady=(SPACE_S, 0))
        lbl_out = ctk.CTkLabel(r_body, text="", font=FONT_SMALL, text_color=MUTED,
                               anchor="w", justify="left")
        lbl_out.pack(fill="x", pady=(SPACE_XS, 0))

        wrapped: "list[ctk.CTkLabel]" = [lbl_notes, lbl_out, lbl_msg]

        def _wrap(e: "Any") -> None:
            for lbl in wrapped:
                lbl.configure(wraplength=max(200, e.width - 16))
        r_body.bind("<Configure>", _wrap)

        # ── loading ──

        def _refresh_animals() -> None:
            for w in an_grid.winfo_children():
                w.destroy()
            an = data["animals"]
            heads = ("Use", "Subject", "Sex", "Group", "Condition", "File", "Data · QC")
            for c, h in enumerate(heads):
                ctk.CTkLabel(an_grid, text=h, font=FONT_SMALL, text_color=MUTED,
                             anchor="w").grid(row=0, column=c, sticky="w", padx=(0, SPACE_M))
            an_grid.grid_columnconfigure(5, weight=1)
            if an is None or an.empty:
                ctk.CTkLabel(an_grid, text="No group table: From an experiment…, Choose recordings… or Open Excel…"
                             if data["sheets"] is None
                             else "No animal left: Add open recording…",
                             font=FONT_SMALL, text_color=MUTED).grid(row=1, column=0,
                                                                     columnspan=7, sticky="w")
                return
            groups = sorted({str(g) for g in an["group"] if str(g)}, key=str.casefold)
            conds = sorted({str(c) for c in an.get("condition", pd.Series(dtype=str)) if str(c)},
                           key=str.casefold)
            for i, (_, r) in enumerate(an.iterrows(), start=1):
                key = (r["subject"], r["file"])
                var = tk.BooleanVar(value=bool(r["use"]))
                chk = ctk.CTkCheckBox(an_grid, text="", variable=var, width=16, fg_color=BLUE,
                                      checkmark_color="white", border_color=BORDER2,
                                      command=lambda k=key, v=var: _set_animal(k, "use", v.get()))
                chk.grid(row=i, column=0, sticky="w", padx=(0, SPACE_M), pady=1)
                ctk.CTkLabel(an_grid, text=str(r["subject"]), font=FONT_SMALL,
                             text_color=TEXT, anchor="w").grid(row=i, column=1, sticky="w",
                                                               padx=(0, SPACE_M))
                cb_sex = ctk.CTkComboBox(an_grid, width=64, values=["M", "F", ""],
                                         command=lambda v, k=key: _set_animal(k, "sex", v),
                                         **combo_style())
                cb_sex.set(str(r["sex"]))
                cb_sex.grid(row=i, column=2, sticky="w", padx=(0, SPACE_M), pady=1)
                cb_g = ctk.CTkComboBox(an_grid, width=130, values=groups or [""],
                                       command=lambda v, k=key: _set_animal(k, "group", v),
                                       **combo_style())
                cb_g.set(str(r["group"]))
                cb_g.grid(row=i, column=3, sticky="w", padx=(0, SPACE_M), pady=1)
                for ev in ("<Return>", "<FocusOut>"):
                    cb_g._entry.bind(ev, lambda _e, k=key, c=cb_g: _set_animal(k, "group", c.get()))
                cb_c = ctk.CTkComboBox(an_grid, width=110, values=conds or [""],
                                       command=lambda v, k=key: _set_animal(k, "condition", v),
                                       **combo_style())
                cb_c.set(str(r.get("condition", "") or ""))
                cb_c.grid(row=i, column=4, sticky="w", padx=(0, SPACE_M), pady=1)
                for ev in ("<Return>", "<FocusOut>"):
                    cb_c._entry.bind(ev, lambda _e, k=key, c=cb_c:
                                     _set_animal(k, "condition", c.get()))
                ctk.CTkLabel(an_grid, text=str(r["file"]), font=FONT_SMALL, text_color=TEXT,
                             anchor="w").grid(row=i, column=5, sticky="w", padx=(0, SPACE_M))
                ctk.CTkLabel(an_grid, text=gd.data_text(r), font=FONT_SMALL,
                             text_color=GREEN if r["use"] else MUTED,
                             anchor="w").grid(row=i, column=6, sticky="w")
                b_rm = ctk.CTkButton(an_grid, text="✕", width=26,
                                     command=lambda k=key: _remove_animal(k),
                                     **button_style("link", height=22, text_color=MUTED))
                b_rm.grid(row=i, column=7, sticky="e", padx=(SPACE_S, 0))
                tip(b_rm, "Remove this recording from the group table (every sheet)")

        def _persist(what: str) -> bool:
            """Write the table back to its Excel file (a table held in
            memory is only changed there)."""
            if not st["path"]:
                _say(f"✓  {what} (in memory: Save as Excel… to keep it)", GREEN)
                return True
            try:
                gd.write_sheets(st["path"], data["sheets"])
            except Exception as exc:
                _say(f"⚠  Not saved in {os.path.basename(st['path'])}: {exc} "
                     "(is it open in Excel?)", ORANGE)
                return False
            _say(f"✓  {what} saved", GREEN)
            return True

        def _remove_animal(key: "tuple[str, str]") -> None:
            if data["sheets"] is None:
                return
            if not messagebox.askyesno(
                    "Group table", f"Remove {key[0]} ({key[1]}) from {_table_name()}?",
                    parent=win):
                return
            gd.remove_recording(data["sheets"], key[0], key[1])
            data["animals"] = gd.animals_frame(data["sheets"])
            _persist(f"{key[0]} removed")
            _summary()
            _refresh_animals()
            _fill_choices()
            _changed()

        def _set_animal(key: "tuple[str, str]", field_: str, value: Any) -> None:
            an = data["animals"]
            if an is None:
                return
            if field_ == "sex":
                value = normalise_sex(value)
            elif field_ in ("group", "condition"):
                value = str(value).strip()
            if field_ not in an.columns:
                an[field_] = ""
            m = (an["subject"] == key[0]) & (an["file"] == key[1])
            if not m.any() or an.loc[m, field_].iloc[0] == value:
                return
            an.loc[m, field_] = value
            data["sheets"][gd.SHEET_ANIMALS] = an[list(gd.ANIMAL_COLUMNS)].copy()
            _persist(f"{key[0]}: {field_}")
            _summary()
            if field_ in ("group", "condition"):
                _refresh_animals()
            # Its message is kept through the run it starts (cleared by the
            # next one, so it does not go stale).
            data["keep_msg"] = True
            _changed()

        def _guess_conditions() -> None:
            an = data["animals"]
            if an is None or data["sheets"] is None:
                _say("Open a group table first", ORANGE)
                return
            guess = gcond.guess_conditions(an)
            if not guess:
                _say("No condition to guess: no subject has several recordings with an empty "
                     "Condition whose file names tell them apart. Type them in Animals.", ORANGE)
                return
            if "condition" not in an.columns:
                an["condition"] = ""
            for (s_, f_), c_ in guess.items():
                an.loc[(an["subject"] == s_) & (an["file"] == f_), "condition"] = c_
            data["sheets"][gd.SHEET_ANIMALS] = an[list(gd.ANIMAL_COLUMNS)].copy()
            found = sorted(set(guess.values()), key=str.casefold)
            _persist(f"Condition of {len(guess)} recordings from their file names "
                     f"({', '.join(found)}): check them")
            data["keep_msg"] = True
            _refresh_animals()
            _changed()

        def _summary() -> None:
            an = data["animals"]
            sheets = data["sheets"] or {}
            if an is None:
                lbl_file.configure(text="No group table open")
                return
            nm = int((an["sex"] == "M").sum())
            nf = int((an["sex"] == "F").sum())
            groups = an.loc[an["group"].astype(str) != "", "group"].value_counts()
            parts = [_table_name(), f"{len(an)} animals", f"{nf} F / {nm} M"]
            if len(groups):
                parts.append(", ".join(f"{g} {n}" for g, n in groups.items()))
            kinds = [n for n, k in (("segments", gd.SHEET_SEGMENTS), ("whole", gd.SHEET_WHOLE),
                                    ("time course", gd.SHEET_TIME), ("events", gd.SHEET_EVENTS))
                     if k in sheets and len(sheets[k])]
            parts.append(", ".join(kinds) or "no data yet")
            lbl_file.configure(text="  ·  ".join(parts))

        def _load(path: str, quiet: bool = False) -> bool:
            try:
                sheets = gd.read_sheets(path)
            except Exception as exc:
                msg = f"{os.path.basename(path)}: {exc}"
                if quiet:
                    _say(f"⚠  {msg}", ORANGE)
                else:
                    messagebox.showerror("Group table", msg, parent=win)
                return False
            st["path"], st["name"] = path, ""
            _show(sheets)
            return True

        def _show(sheets: "Optional[dict]") -> None:
            """The table *sheets* (None: none) in every card."""
            data["sheets"] = sheets
            # A table only in memory (from saved sessions, not saved as
            # Excel yet) is kept with the page's choices: a rebuild of the
            # page (theme change) shows it again, with its edits.
            st["mem_sheets"] = sheets if not st["path"] else None
            data["animals"] = None if sheets is None else gd.animals_frame(sheets)
            data["res"] = None
            _summary()
            _refresh_animals()
            _fill_choices()
            _set_tab_state(sheets is not None)
            _buttons_state()
            _changed()

        def _set_tab_state(loaded: bool) -> None:
            tabs = getattr(self, "tabs", None)
            if tabs is None:
                return
            from ecg.ui.freshness import NOT_COMPUTED, UP_TO_DATE
            try:
                tabs.set_state(TAB_GROUP, UP_TO_DATE if loaded else NOT_COMPUTED,
                               (f"group table {_table_name()}",) if loaded
                               else ("no group table open",))
            except (tk.TclError, KeyError, AttributeError):
                log.debug("Group tab state not set", exc_info=True)

        def _fill_choices() -> None:
            sheets = data["sheets"] or {}
            seg = sheets.get(gd.SHEET_SEGMENTS)
            tags = gc.segment_tags(seg) if seg is not None and len(seg) else []
            # A disabled combo ignores set(): All pairs disabled them.
            cb_a.configure(values=tags or [""], state="readonly")
            cb_b.configure(values=tags or [""], state="readonly")
            if tags:
                a = st["a"] if st["a"] in tags else tags[0]
                b = st["b"] if st["b"] in tags and st["b"] != a else \
                    next((t for t in tags if t != a), a)
                cb_a.set(a)
                cb_b.set(b)
            labels = gd.annotation_labels(sheets.get(gd.SHEET_ANNOT))
            cb_stim.configure(values=labels or [""])
            cb_stim.set(st["stim"] if st["stim"] in labels else (labels[0] if labels else ""))
            evs = [ALL_EVENTS] + gc.event_labels(sheets)
            cb_ev.configure(values=evs)
            cb_ev.set(st["event"] if st["event"] in evs else ALL_EVENTS)
            cfgs = gc.event_configs(sheets)
            cb_cfg.configure(values=cfgs or [""])
            cb_cfg.set(st["ev_config"] if st["ev_config"] in cfgs else (cfgs[0] if cfgs else ""))

        def _open() -> None:
            start = os.path.dirname(st["path"]) if st["path"] else None
            path = filedialog.askopenfilename(
                parent=win, title="Open a group table",
                filetypes=[("Excel workbook", "*.xlsx"), ("All files", "*.*")],
                initialdir=start)
            if path:
                _load(path)

        def _reload() -> None:
            if st["path"]:
                _load(st["path"])

        def _from_sessions() -> None:
            from ecg.io import db
            names = db.project_names()
            if not names:
                messagebox.showinfo(
                    "Group from an experiment",
                    "No saved session belongs to an experiment yet: choose the experiment "
                    "when a recording is opened (or click its name in the header) and Save "
                    "Session for each recording.",
                    parent=win)
                return
            # The experiments of this computer first, the last used first.
            from ecg.io import experiments as _ex
            order = [e.name for e in _ex.known()]
            low = {n.strip().casefold(): n for n in names}
            names = ([low.pop(o.strip().casefold()) for o in order if o.strip().casefold() in low]
                     + sorted(low.values(), key=str.casefold))
            from ecg.core import segment_plan as sp
            from ecg.io.group_sessions import AS_SAVED
            try:
                cfgs = {t.name: t for t in sp.user_templates(sp.TEMPLATES_PATH)}
            except Exception as exc:
                log.warning("configurations not read: %s", exc)
                cfgs = {}
            def _bands() -> "Any":
                get = getattr(self, "_get_freq_bands", None)
                return get() if get is not None else DEFAULT_BANDS
            picked = ask_project(win, names, list(cfgs))
            if not picked:
                return
            project, seg_choice = (picked, AS_SAVED) if isinstance(picked, str) else picked
            review: "list[dict]" = []
            try:
                sheets, added, skipped = project_sheets(
                    project, cfgs.get(seg_choice), _bands(), review)
            except Exception as exc:
                messagebox.showerror("Group from saved sessions", str(exc), parent=win)
                return
            if not added:
                text = f"⚠  {project}: no saved session could be used"
                if skipped:
                    text += "  ·  " + "; ".join(skipped)
                _say(text, ORANGE)
                return
            st["path"], st["name"] = "", project
            _show(sheets)
            n_seg = sum(1 for r in review if r["ok"])
            text = (f"✓  {project}: {len(added)} recording{'s' if len(added) != 1 else ''} "
                    f"from the saved sessions, {n_seg} with segments "
                    "(in memory: Save as Excel… to keep it)")
            if skipped:
                text += "  ·  left out: " + "; ".join(skipped)
            no_seg = [r for r in review if not r["ok"] or r["notes"]]
            _say(text, GREEN if not skipped and not no_seg else ORANGE)
            if review:
                show_session_review(win, project, review)

        def _configs() -> "dict[str, Any]":
            from ecg.core import segment_plan as sp
            try:
                return {t.name: t for t in sp.user_templates(sp.TEMPLATES_PATH)}
            except Exception as exc:
                log.warning("configurations not read: %s", exc)
                return {}

        def _add_items(items: "list") -> "Optional[int]":
            """Put *items* ((subject, sex, file, lines)) in the table open (its
            file rewritten once), else in a new table held in memory. The
            animals in the table, or None when it could not be written."""
            if data["sheets"] is not None and st["path"]:
                try:
                    n, _rep = gd.add_recordings(st["path"], items)
                except Exception as exc:
                    messagebox.showerror("Group table", str(exc), parent=win)
                    return None
                _load(st["path"], quiet=True)
                return n
            sheets = data["sheets"] if data["sheets"] is not None else {}
            if data["sheets"] is None:
                st["path"], st["name"] = "", "group"
            for subject, sex, fp, lines in items:
                gd.add_to_sheets(sheets, subject, sex, fp, lines)
            _show(sheets)
            return len(sheets.get(gd.SHEET_ANIMALS, ()))

        def _choose_recordings() -> None:
            from ecg.io import db
            from ecg.io.group_sessions import AS_SAVED
            recs = [r for r in db.recent_recordings(limit=5000) if r.get("filepath")]
            if not recs:
                messagebox.showinfo(
                    "Group: choose recordings",
                    "No saved session yet: open a recording, analyse it and Save Session.",
                    parent=win)
                return
            cfgs = _configs()
            picked = ask_recordings(win, recs, list(cfgs))
            if not picked:
                return
            paths, seg_choice = picked
            get = getattr(self, "_get_freq_bands", None)
            review: "list[dict]" = []
            try:
                items, added, skipped = recordings_items(
                    paths, cfgs.get(seg_choice) if seg_choice != AS_SAVED else None,
                    get() if get is not None else DEFAULT_BANDS, review)
            except Exception as exc:
                messagebox.showerror("Group: choose recordings", str(exc), parent=win)
                return
            if not items:
                _say("⚠  no saved session could be used"
                     + ("  ·  " + "; ".join(skipped) if skipped else ""), ORANGE)
                return
            n = _add_items(items)
            if n is None:
                return
            text = (f"✓  {len(added)} recording{'s' if len(added) != 1 else ''} added to "
                    f"{_table_name()} ({n} animals)")
            if skipped:
                text += "  ·  left out: " + "; ".join(skipped)
            no_seg = [r for r in review if not r["ok"] or r["notes"]]
            _say(text, GREEN if not skipped and not no_seg else ORANGE)
            if review:
                show_session_review(win, "Chosen recordings", review)

        def _add_segment_files() -> None:
            from ecg.io import segment_import as si
            paths = filedialog.askopenfilenames(
                parent=win, title="Compare segments results of each mouse (Excel)",
                filetypes=[("Excel workbook", "*.xlsx"), ("All files", "*.*")])
            if not paths:
                return
            seg = (data["sheets"] or {}).get(gd.SHEET_SEGMENTS)
            files, left = si.read_segment_files(list(paths), seg)
            if files:
                items = [(f.subject, f.sex, f.file, {gd.SHEET_SEGMENTS: f.line})
                         for f in files]
                n = _add_items(items)
                if n is None:
                    return
                warn = sum(1 for f in files if f.notes)
                text = (f"✓  {len(files)} segment file{'s' if len(files) != 1 else ''} added "
                        f"to {_table_name()} ({n} animals)")
                if warn:
                    text += f"  ·  ⚠ {warn} with other windows: see the list"
                if left:
                    text += f"  ·  {len(left)} left out"
                _say(text, GREEN if not warn and not left else ORANGE)
            else:
                _say("⚠  no Compare segments result in "
                     + "; ".join(left), ORANGE)
            if left or any(f.notes for f in files):
                show_file_review(win, "Segment files", files, left)

        def _add_open() -> None:
            if data["sheets"] is not None and not st["path"]:
                try:
                    n, replaced, what = self._add_open_recording_to_group_table(
                        "", sheets=data["sheets"])
                except Exception as exc:
                    messagebox.showerror("Group table", str(exc), parent=win)
                    return
                _show(data["sheets"])
                _say(f"✓  {what} — {'updated in' if replaced else 'added to'} "
                     f"{_table_name()} ({n} animals)", GREEN)
                return
            path = st["path"] if data["sheets"] is not None else ""
            if not path:
                path = filedialog.asksaveasfilename(
                    parent=win, title="Group table: add the recording open (created if new)",
                    defaultextension=".xlsx", initialfile="group_table.xlsx",
                    confirmoverwrite=False,
                    filetypes=[("Excel workbook", "*.xlsx"), ("All files", "*.*")])
                if not path:
                    return
            try:
                n, replaced, what = self._add_open_recording_to_group_table(path)
            except Exception as exc:
                messagebox.showerror("Group table", str(exc), parent=win)
                return
            if not _load(path):
                return
            _say(f"✓  {what} — {'updated in' if replaced else 'added to'} "
                 f"{os.path.basename(path)} ({n} animals)", GREEN)

        def _save_as() -> None:
            if data["sheets"] is None:
                return
            path = filedialog.asksaveasfilename(
                parent=win, title="Save the group table as",
                defaultextension=".xlsx",
                initialfile=os.path.basename(st["path"]) if st["path"]
                else f"{st['name'] or 'group_table'}.xlsx",
                initialdir=os.path.dirname(st["path"]) or None,
                filetypes=[("Excel workbook", "*.xlsx"), ("All files", "*.*")])
            if not path:
                return
            try:
                gd.write_sheets(path, data["sheets"])
            except Exception as exc:
                messagebox.showerror("Group table", str(exc), parent=win)
                return
            st["path"], st["name"] = path, ""
            _summary()
            _set_tab_state(True)
            _buttons_state()
            _say(f"✓  Saved as {os.path.basename(path)}", GREEN)

        def _close() -> None:
            if data["sheets"] is None:
                return
            if not st["path"] and not messagebox.askyesno(
                    "Group table", f"Close {_table_name()}? It was never saved as Excel.",
                    parent=win):
                return
            st["path"], st["name"] = "", ""
            _show(None)
            _say("")

        btns: "dict[str, ctk.CTkButton]" = {}

        def _buttons_state() -> None:
            have = data["sheets"] is not None
            rec = recording_open_name(self)
            for key, on in (("reload", bool(st["path"])), ("save", have), ("close", have),
                            ("add", bool(rec))):
                b = btns.get(key)
                if b is not None:
                    b.configure(state="normal" if on else "disabled")
            lbl_rec.configure(text=recording_line(rec))

        for where, key, text, cmd, tiptext in (
                ("start", "sessions", "From an experiment…", _from_sessions,
                 "Make the group from every saved session of an experiment (chosen when the "
                 "recording was opened: the Project of the Recording sheet), without "
                 "reopening the files and without an Excel "
                 "file: whole-recording metrics, time course, annotations and event-locked "
                 "results. Save as Excel… keeps it as a file."),
                ("start", "choose", "Choose recordings…", _choose_recordings,
                 "Tick the saved sessions to compare, one by one, whatever their experiment: "
                 "they are added to the table open, else make a new one (in memory: Save as "
                 "Excel… keeps it). Segments: each session's own rows, or one configuration "
                 "for every mouse."),
                ("start", "open", "Open Excel…", _open,
                 "Open a group table (.xlsx) saved before: one animal per recording"),
                ("add", "segfiles", "Add segment files…", _add_segment_files,
                 "Add the Compare segments result of each mouse, exported as Excel "
                 "(Compare segments, Excel…, or the main export): one line per file in the "
                 "Group sheet. Their windows are checked: the same segments, as long and as "
                 "far apart as in the table (or the first file)."),
                ("add", "add", "Add open recording…", _add_open,
                 "Write the recording open to the table: its whole-recording metrics and time "
                 "course (after Analyze), its annotations, its event-locked results (saved to "
                 "the registry) and its Compare segments result. A recording already in it is "
                 "replaced; its group stays."),
                ("table", "reload", "Reload", _reload,
                 "Read the Excel file again (rows added since count)"),
                ("table", "save", "Save as Excel…", _save_as,
                 "Write the table to a .xlsx file of your choice"),
                ("table", "close", "✕  Close", _close,
                 "Close the table (the Excel file is kept as it is)")):
            b = ctk.CTkButton(rows_of[where], text=text, width=0, command=cmd,
                              **button_style("secondary"))
            b.pack(side="left", padx=(0, SPACE_S))
            tip(b, tiptext)
            btns[key] = b
        lbl_file.pack(side="left", fill="x", expand=True, padx=(SPACE_S, 0))

        # ── running ──

        def _read_options() -> None:
            st["by"] = seg_by.get()
            st["analysis"] = seg_an.get()
            st["a"], st["b"] = cb_a.get(), cb_b.get()
            st["stim"], st["tc_metric"] = cb_stim.get(), cb_tcm.get()
            for k, e in (("bin", e_bin), ("from", e_from), ("to", e_to), ("w0", e_w0),
                         ("w1", e_w1)):
                st[k] = e.get().strip()
            st["delta"] = bool(chk_delta.get())
            st["lines"] = bool(chk_lines.get())
            st["pairs"] = cb_pairs.get()
            st["leave_out"] = bool(chk_leave.get())
            st["pct"] = bool(chk_pct.get())
            ref_mode = st["pairs"] == gc.PAIRS_REF
            cb_a.configure(state="disabled" if st["pairs"] == gc.PAIRS_ALL else "readonly")
            cb_b.configure(state="disabled" if st["pairs"] != gc.PAIRS_ONE else "readonly")
            lbl_cmp.configure(text="Reference" if ref_mode else "Compare")
            lbl_vs.configure(text_color=MUTED if st["pairs"] == gc.PAIRS_ONE else BORDER2)
            chk_pct.configure(state="normal" if ref_mode or (
                st["by"] == gcond.BY_CONDITION and st["pairs"] == gc.PAIRS_ONE) else "disabled")
            st["event"] = cb_ev.get()
            st["ev_config"] = cb_cfg.get()
            src = {gc.AN_SEGMENTS: chk_all_seg, gc.AN_WHOLE: chk_all_wh,
                   gc.AN_EVENTS: chk_all_ev}.get(st["analysis"])
            if src is not None:
                st["all"] = bool(src.get())

        def _sync_all_checks() -> None:
            for c in (chk_all_seg, chk_all_wh, chk_all_ev):
                c.select() if st["all"] else c.deselect()

        def _analysis_changed() -> None:
            st["analysis"] = seg_an.get()
            _sync_all_checks()
            _show_options()
            _changed()

        def _show_options() -> None:
            for name, fr in frames.items():
                if name == seg_an.get():
                    fr.pack(fill="x")
                else:
                    fr.pack_forget()

        def _run() -> "Optional[gc.GroupResult]":
            sheets, an = data["sheets"], data["animals"]
            if sheets is None or an is None:
                return None
            mode = st["analysis"]
            metrics = "all" if st["all"] else None
            if st["by"] == gcond.BY_CONDITION:
                if mode == gc.AN_SEGMENTS:
                    return gcond.analyse_segments_by_condition(
                        sheets, an, st["a"], st["b"], metrics, pairs=st["pairs"],
                        leave_out=st["leave_out"], pct=st["pct"])
                if mode == gc.AN_WHOLE:
                    return gcond.analyse_whole_by_condition(sheets, an, metrics)
                raise ValueError("By Condition works on Pre/Post segments and Whole recording "
                                 "(not yet on the time course or the event-locked results).")
            if mode == gc.AN_SEGMENTS:
                return gc.analyse_segments(sheets, an, st["by"], st["a"], st["b"], metrics,
                                           pairs=st["pairs"], leave_out=st["leave_out"],
                                           pct=st["pct"])
            if mode == gc.AN_WHOLE:
                return gc.analyse_whole(sheets, an, st["by"], metrics)
            if mode == gc.AN_EVENTS:
                ev = "" if st["event"] == ALL_EVENTS else st["event"]
                return gc.analyse_events(sheets, an, st["by"], ev, metrics,
                                         config=st["ev_config"] or None)
            if not st["stim"]:
                annot = sheets.get(gd.SHEET_ANNOT)
                if gd.annotation_labels(annot):
                    raise ValueError("Choose the Time 0 annotation (the stimulation) to align "
                                     "the time course on.")
                if annot is not None and len(annot):
                    raise ValueError("Choose the Time 0 annotation: those of the table have no "
                                     "name. Name the stimulation in each recording, then Add "
                                     "open recording.")
                raise ValueError("No annotation in the table to align on: annotate the "
                                 "stimulation in each recording, then Add open recording.")
            return gc.analyse_time(
                sheets, an, st["by"], st["stim"], st["tc_metric"],
                bin_s=_bin_size(e_bin), start_min=_float(e_from, -10.0),
                end_min=_float(e_to, 30.0),
                window_min=(_float(e_w0, 0.0), _float(e_w1, 5.0)), delta=st["delta"])

        def _changed() -> None:
            _read_options()
            if not data.pop("keep_msg", False) and lbl_msg.cget("text"):
                _say("")
            # An export's message is about the previous result.
            lbl_out.configure(text="")
            if data["sheets"] is None:
                if data["res"] is not None or btn_fig.cget("state") == "normal":
                    data["res"] = None
                    _show_result(None, "Open a group table")
                return
            try:
                res = _run()
            except Exception as exc:
                data["res"] = None
                _show_result(None, str(exc))
                return
            data["res"] = res
            _show_result(res)

        def _show_result(res: "Optional[gc.GroupResult]", error: str = "") -> None:
            txt.configure(state="normal")
            txt.delete("1.0", "end")
            for b in (btn_stats, btn_fig, btn_prism):
                b.configure(state="normal" if res is not None else "disabled")
            if res is None:
                txt.insert("end", error, "head")
                txt.configure(height=2, state="disabled")
                lbl_notes.configure(text="")
                slot.update(lambda fig: fig.text(0.5, 0.5, error or "No result",
                                                 ha="center", va="center", color="#888"))
                return
            d = res.display
            cols = [c for c in d.columns if not str(c).startswith("_")]
            import tkinter.font as tkfont
            f_body = tkfont.Font(font=txt.cget("font"))
            f_head = tkfont.Font(font=(THEME.font_family, _fsize, "bold"))
            width = {c: max([f_head.measure(str(c))] + [f_body.measure(str(v)) for v in d[c]])
                     for c in cols}
            x, stops = 0, []
            for c in cols[:-1]:
                x += width[c] + int(20 * _scale)
                stops += [x, "left"]
            txt.configure(tabs=tuple(stops))
            txt.insert("end", "\t".join(cols) + "\n", "head")
            # Several metrics: one section per family (Heart rate, HRV time
            # domain...), the metrics in their own order inside.
            n_lines = 1
            n_heads = 0
            for head, rows in gc.display_by_family(d):
                if head:
                    txt.insert("end", head.upper() + "\n", "family")
                    n_lines += 1
                    n_heads += 1
                for i, (_, r) in enumerate(rows.iterrows()):
                    tags = ("stripe",) if i % 2 else ()
                    p = r.get("_p")
                    if isinstance(p, float) and math.isfinite(p) and p < 0.05:
                        tags += ("sig",)
                    txt.insert("end", "\t".join(str(r[c]) for c in cols) + "\n", tags)
                    n_lines += 1
            # The headers' space above (spacing1) is not counted in lines.
            n_lines += -(-n_heads * SPACE_S // max(1, f_body.metrics("linespace") + 6))
            # Every row shown: the box grows to the whole table and the page
            # scrolls (a box capped at 30 lines, without a scrollbar, hid
            # everything past the 30th line with All metrics).
            txt.configure(height=n_lines + 1, state="disabled")
            lbl_notes.configure(text="\n".join(f"⚠  {n}" for n in res.notes))
            _fig_choices(res)
            _draw()

        def _fig_choices(res: "gc.GroupResult") -> None:
            """The view pills (shown when the result has an all-segments
            figure) and the metric list of the figure shown."""
            has_all = _with_all_segments(res)
            if has_all and not seg_view.winfo_manager():
                seg_view.pack(side="left", padx=(SPACE_M, 0))
            elif not has_all and seg_view.winfo_manager():
                seg_view.pack_forget()
            data_f = figure_data(res, st["fig_all"])
            fm = []
            if data_f.get("kind") in ("paired", "dots", "segments"):
                fm = list(data_f.get("values", {})) + list(data_f.get("poincare") or {})
            if fm:
                cb_fm.configure(values=fm)
                # Else the first of the first family: Mean HR, not Beats.
                cb_fm.set(st["fig_metric"] if st["fig_metric"] in fm else cb_fm.first())
                if not cb_fm.winfo_manager():
                    cb_fm.pack(side="right")
            elif cb_fm.winfo_manager():
                cb_fm.pack_forget()

        def _segment_count() -> int:
            seg = (data["sheets"] or {}).get(gd.SHEET_SEGMENTS)
            try:
                return len(gc.segment_tags(seg)) if seg is not None and len(seg) else 0
            except Exception:
                return 0

        def _with_all_segments(res: "gc.GroupResult") -> bool:
            """Whether the figure can show every segment at once (Pre/Post
            segments tested by pair, the table holding 3 segments or more).
            Its figure (that of All vs reference, the tests left aside) is
            made the first time that view is shown, then kept with *res*."""
            if res.figure.get("all_segments"):
                return True
            if (st["analysis"] != gc.AN_SEGMENTS or st["pairs"] == gc.PAIRS_REF
                    or res.figure.get("kind") not in ("paired", "segments")
                    or _segment_count() < 3):
                return False
            if not st["fig_all"]:
                return True                      # made when chosen
            sheets, an = data["sheets"], data["animals"]
            seg = sheets.get(gd.SHEET_SEGMENTS)
            tags = gc.segment_tags(seg)
            ref = st["a"] if st["a"] in tags else tags[0]
            metrics = "all" if st["all"] else None
            try:
                if st["by"] == gcond.BY_CONDITION:
                    whole = gcond.analyse_segments_by_condition(
                        sheets, an, ref, "", metrics, pairs=gc.PAIRS_REF,
                        leave_out=st["leave_out"])
                else:
                    whole = gc.analyse_segments_vs_reference(
                        sheets, an, st["by"], ref, metrics, leave_out=st["leave_out"])
            except Exception as exc:
                log.debug("all-segments figure not made: %s", exc)
                return False
            if whole.figure.get("kind") != "segments":
                return False
            res.figure["all_segments"] = whole.figure
            return True

        def _fig_view(v: str) -> None:
            st["fig_all"] = v == FIG_ALL_SEGMENTS
            res = data["res"]
            if res is None:
                return
            _fig_choices(res)
            _draw()

        def _draw() -> None:
            res = data["res"]
            if res is None:
                return
            if cb_fm.winfo_manager():
                st["fig_metric"] = cb_fm.get()
            slot.update(lambda fig: draw_group_tab_figure(
                fig, res, metric=st["fig_metric"] or None, show_animals=st["lines"],
                all_segments=st["fig_all"]))

        # ── exports ──

        def _base() -> str:
            return os.path.splitext(os.path.basename(st["path"] or "group"))[0]

        def _said(text: str, ok: bool = True) -> None:
            lbl_out.configure(text=("✓  " if ok else "⚠  ") + text,
                              text_color=GREEN if ok else RED)

        def _save_stats() -> None:
            res = data["res"]
            if res is None:
                return
            path = filedialog.asksaveasfilename(
                parent=win, title="Save the group statistics", defaultextension=".xlsx",
                initialfile=f"{_base()}_{_file_tag(res.analysis)}_stats.xlsx",
                initialdir=os.path.dirname(st["path"]) or None,
                filetypes=[("Excel workbook", "*.xlsx"), ("All files", "*.*")])
            if not path:
                return
            try:
                gc.write_results(path, res, os.path.basename(st["path"]))
            except Exception as exc:
                messagebox.showerror("Group statistics", str(exc), parent=win)
                return
            _said(f"statistics → {os.path.basename(path)}")

        def _save_figure() -> None:
            res = data["res"]
            if res is None:
                return
            path = filedialog.asksaveasfilename(
                parent=win, title="Save the group figure", defaultextension=".png",
                initialfile=f"{_base()}_{_file_tag(res.analysis)}.png",
                initialdir=os.path.dirname(st["path"]) or None,
                filetypes=[("PNG image (300 dpi)", "*.png"), ("PDF (vector)", "*.pdf"),
                           ("SVG (vector)", "*.svg"), ("All files", "*.*")])
            if not path:
                return
            fig = Figure(figsize=FIG_SIZE, dpi=300, facecolor="white", layout="constrained")
            try:
                # On white whatever the theme on screen.
                with publication_style():
                    draw_group_tab_figure(fig, res, metric=st["fig_metric"] or None,
                                          show_animals=st["lines"], all_segments=st["fig_all"])
                    fig.savefig(path, dpi=300, facecolor="white", bbox_inches="tight")
            except Exception as exc:
                messagebox.showerror("Group figure", str(exc), parent=win)
                return
            finally:
                plt.close(fig)
            _said(f"figure → {os.path.basename(path)}")

        def _notes(res: "gc.GroupResult") -> "list[tuple[str, Any]]":
            return ([("Group table", os.path.basename(st["path"]))] + list(res.settings)
                    + [("Groups", ", ".join(f"{g}" for g in res.groups)),
                       ("Animals", res.n_animals)] + [("Note", n) for n in res.notes]
                    + grouped_notes(res.prism))

        def _prism_new() -> None:
            res = data["res"]
            if res is None:
                return
            path = filedialog.asksaveasfilename(
                parent=win, title="Export to GraphPad Prism", defaultextension=".pzfx",
                initialfile=f"{_base()}_{_file_tag(res.analysis)}.pzfx",
                initialdir=os.path.dirname(st["path"]) or None,
                filetypes=[("GraphPad Prism", "*.pzfx"), ("All files", "*.*")])
            if not path:
                return
            try:
                n = write_metric_pzfx(res.prism, path, notes=_notes(res))
            except Exception as exc:
                log.exception("group tab Prism export")
                messagebox.showerror("Prism export", str(exc), parent=win)
                return
            _said(f"Prism: {n} tables → {os.path.basename(path)}")

        def _prism_fill(tpl: "Optional[str]" = None) -> None:
            from ecg.ui.compare_segments import (
                PRISM_DIRECT_HINT, ask_filled_path, ask_prism_template,
            )
            res = data["res"]
            if res is None:
                return
            direct = bool(tpl)          # "One click": the last template, not chosen
            tpl = tpl or ask_prism_template(self, win)
            if not tpl:
                return
            out = ask_filled_path(win, tpl, _base())
            if not out:
                return
            try:
                report = fill_template(tpl, res.prism, out,
                                       notes=_notes(res) + [("Prism template",
                                                             os.path.basename(tpl))])
            except Exception as exc:
                if not isinstance(exc, PrismTemplateError):
                    log.exception("group tab Prism template")
                messagebox.showerror("Prism template", str(exc), parent=win)
                return
            _said(f"Prism template {os.path.basename(tpl)}: {report.summary()} → "
                  f"{os.path.basename(out)}" + (f" ({PRISM_DIRECT_HINT})" if direct else ""),
                  ok=not report.warn)

        def _prism() -> None:
            from ecg.ui.compare_segments import prism_click
            prism_click(self, win, btn_prism, _prism_new, _prism_fill)

        btn_stats = ctk.CTkButton(r_btns, text="Excel… (statistics)", width=0,
                                  command=_save_stats, state="disabled",
                                  **button_style("accent"))
        btn_fig = ctk.CTkButton(r_btns, text="Figure…", width=0, command=_save_figure,
                                state="disabled", **button_style("secondary"))
        btn_prism = ctk.CTkButton(r_btns, text="Prism…", width=0,
                                  command=_prism, state="disabled", **button_style("accent"))
        for b in (btn_stats, btn_prism, btn_fig):   # Excel, Prism, then the figure
            b.pack(side="left", padx=(0, SPACE_S))
        from ecg.ui.compare_segments import bind_prism_menu
        bind_prism_menu(self, win, btn_prism, _prism_new, _prism_fill)
        tip(btn_stats, "Excel: the results table, every number behind it (means, SEM, n, "
                       "tests, Holm), the ANOVA, the per-animal values and the settings")
        tip(btn_prism, "GraphPad Prism: per group one table per metric (one row per animal), "
                       "the changes by group, the time course as XY tables, and with two "
                       "groups or conditions or more a Grouped table per metric (rows: "
                       "segments, a data set per group, a subcolumn per animal) for the "
                       "two-way RM ANOVA; new file or "
                       "poured into your template. Tick \"One click\" in its menu to fill "
                       "your last template at once; right-click for the menu again")
        lbl_hint = ctk.CTkLabel(r_body, text=(
            "The unit is the animal. Within a group: Wilcoxon signed-rank (paired t beside it); "
            "between groups: Mann-Whitney / Kruskal-Wallis on the change (Welch / ANOVA in the "
            "workbook); RM ANOVA: mixed, Greenhouse-Geisser for time. All vs reference: Friedman / "
            "RM ANOVA over every segment, then each segment vs the reference (Wilcoxon, Holm over "
            "those comparisons). By Condition: one animal's recordings paired across the "
            "conditions (Wilcoxon / Friedman), RM ANOVA condition × segment. Holm over the "
            "metrics "
            "tested (the Data analysed rows — beats, duration, blocks — are described, not "
            "tested): pick your primary metric in advance."), font=FONT_HINT, text_color=MUTED,
            anchor="w", justify="left")
        lbl_hint.pack(fill="x", pady=(SPACE_S, 0))
        wrapped.append(lbl_hint)

        _sync_all_checks()
        _show_options()
        _refresh_animals()
        _buttons_state()
        self._grouptab_reload = _reload
        # Opening the tab says again whether a recording is open (Add open
        # recording… needs one; nothing else on the page does).
        self._grouptab_on_open = _buttons_state
        # Compare segments' 'Open the Group tab' opens the table its group
        # Poincaré shows, so the two tabs show the same table.
        self._grouptab_open = lambda path: _load(path, quiet=True)
        # Nothing is opened by itself: a table chosen in this session (the
        # page rebuilt) comes back.
        if st["path"] and os.path.exists(st["path"]):
            _load(st["path"], quiet=True)
        elif not st["path"] and st.get("mem_sheets") is not None:
            _show(st["mem_sheets"])
