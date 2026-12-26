# -*- coding: utf-8 -*-
"""
ecg.ui.compare_segments
-----------------------
ECGApp Compare segments tab: 1 to 6 windows of the recording, typed in,
their metric table, quality checks, RR tachograms (one panel per pair in
Pairs mode) or Poincaré plots, the export and the group table. Built in the
tab when it opens, rebuilt when the recording or its peaks have changed
since. Mixin of ECGApp (see ecg/ui/app.py).
"""
from __future__ import annotations

import logging
import os
import re
from datetime import datetime
from typing import Any, Optional, TYPE_CHECKING
import customtkinter as ctk  # type: ignore[import-untyped]
from tkinter import filedialog, messagebox, simpledialog
from matplotlib.figure import Figure
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from ecg.core.analysis import lf_min_duration_s, rmssd_limit_text, short_window_text
from ecg.core.metric_families import by_family, family_of
from ecg.core.models import MouseECG
from ecg.ui.widgets import PillGroup, autohide_scrollbar
from ecg.ui.theme import (
    BG, CARD, BORDER, BORDER2, TEXT, MUTED, PLOT, RED, BLUE,
    GREEN, ORANGE, TEAL, SPACE_XS, SPACE_S,
    SPACE_M, SPACE_L, FONT_LABEL, FONT_SMALL, FONT_MICRO,
)
from ecg.ui.theme import combo_style, input_style
from ecg.ui.theme import (
    THEME, CARD_PAD, FONT_HINT, FONT_SECTION_HDR, PAGE_GAP, PAGE_PAD_X, PAGE_PAD_Y,
    card_style,
)
import tkinter as tk
from ecg.ui.theme import CHART, button_style, disabled_style, publication_style
from ecg.ui.poincare_figure import draw_poincare_set
from ecg.io.group_table import append_group_row, group_row
from ecg.io.subject_name import normalise_sex

from ecg.io.segment_export import (
    ComparisonResult, comparison_tsv, pzfx_notes, write_csv, write_pzfx, write_xlsx,
)
from ecg.io import prism_template
from ecg.io.prism_template import PrismTemplateError, fill_template, recording_tables
from ecg.core import segment_plan
from ecg.core.segment_plan import (
    MAX_SEGMENTS, PAIRS, PAIRWISE, apply_config, comparators_caption, comparators_reference,
    comparison_pairs, config_from_rows, default_stim, delete_template, describe_rule,
    find_stim, stim_choices, StimRule,
    quality_flags, reference_comparators, save_template, unique_tags, user_templates,
)
from ecg.ui.mac_input import RESET_CLICK, right_click_sequences
from ecg.ui.plots import CanvasSlot, style_axes
from ecg.ui.tab_keys import TAB_COMPARE

# Mixin of ECGApp: `self: ECGApp` shows pyright the whole app surface, so a
# typo in self.xxx is reported. It is deliberately not a supertype of this
# class, which is the one check switched off here.
# pyright: reportGeneralTypeIssues=false
if TYPE_CHECKING:
    from ecg.ui.app import ECGApp

log = logging.getLogger("ecg")

_VIEWS = ("rr", "hr", "br", "poincare")
# The breathing view: what a segment keeps of the breaths (Breathing tab)
BR_TRACE_KEYS = ("t_br", "br_each", "br_trend")
NO_BREATHS = ("No breaths for these segments: open the Breathing tab "
              "(after Detect Peaks) to find them")


_NO_CONFIG = "(no configuration saved)"
_MARKER_PROMPT = "Stim from a marker"


def segment_interval_metrics(segs: "Optional[list[dict]]" = None
                             ) -> "list[tuple[str, str, str]]":
    """The interval rows of a comparison table: PR, QRS and the wave
    amplitudes (T only while QT is reported, models.QT_REPORTED), those the
    segments carry a value for (all of them without *segs*)."""
    from ecg.core import models as _models
    rows = [m for m in CompareSegmentsMixin._SEGMENT_INTERVAL_METRICS
            if m[0] != "t_amp" or _models.QT_REPORTED]
    if segs is None:
        return rows
    return [m for m in rows
            if any(np.isfinite(s_.get(m[0], np.nan)) for s_ in segs)]


def _templates_path() -> "Any":
    """Where the configurations are kept (segment_plan.TEMPLATES_PATH, read
    at call time so a test can point it elsewhere)."""
    return segment_plan.TEMPLATES_PATH


def ask_config_name(parent: "Any", initial: str = "") -> "Optional[str]":
    """The name of a configuration to save (None: cancelled)."""
    return simpledialog.askstring("Save configuration",
                                  "Name of this configuration:",
                                  initialvalue=initial, parent=parent)


# ── GraphPad Prism: a new file, or a template filled ─────────────────────

PRISM_NEW = "New Prism file…"
PRISM_FILL = "Fill a Prism template…"
PRISM_TIP = ("Fill a Prism template…: make your graphs and tests once in Prism on an "
             "exported file and save it as .pzfx; the app then pours new data into it "
             "(tables matched by title) and Prism redraws the graphs and recomputes the tests. "
             "Tick \"One click\" in the menu and Prism… fills your last template at once; "
             "right-click Prism… for the menu again.")
PRISM_DIRECT = "One click: Prism… fills {name} directly"
PRISM_DIRECT_HINT = "right-click Prism… for the menu"


def prism_tip(app: "Any", widget: "Any", text: str) -> None:
    """The Prism… buttons' explanation, too long for the status bar: in the
    floating tooltip, the template workflow first."""
    bind = getattr(app, "_bind_float_tip", None) or app._bind_hover_tip
    bind(widget, PRISM_TIP + "\n\n" + text)


def prism_menu(parent: "Any", button: "Any", new_cmd: "Any", fill_cmd: "Any",
               app: "Any" = None) -> "tk.Menu":
    """The Prism… menu under *button*: a new file or a template filled and,
    with *app*, the "One click" switch (Prism… then fills the last template
    without this menu: ``prism_click``)."""
    menu = tk.Menu(parent, tearoff=0)
    menu.add_command(label=PRISM_NEW, command=new_cmd)
    menu.add_command(label=PRISM_FILL, command=fill_cmd)
    if app is not None:
        last = last_prism_template(app)
        var = tk.BooleanVar(master=parent,
                            value=prism_template.load_fill_directly(prism_template.PREFS_PATH))
        menu._direct_var = var          # type: ignore[attr-defined]  # kept alive with the menu
        menu.add_separator()
        menu.add_checkbutton(
            label=PRISM_DIRECT.format(name=os.path.basename(last) if last else "the last template"),
            variable=var,
            command=lambda: prism_template.save_fill_directly(var.get(),
                                                              prism_template.PREFS_PATH))
    try:
        menu.tk_popup(button.winfo_rootx(), button.winfo_rooty() + button.winfo_height())
    finally:
        menu.grab_release()
    return menu


def prism_click(app: "Any", parent: "Any", button: "Any", new_cmd: "Any",
                fill_cmd: "Any") -> None:
    """Prism… clicked: with "One click" on and the last template still there,
    *fill_cmd* (template path) at once; otherwise the menu."""
    last = last_prism_template(app)
    if last and prism_template.load_fill_directly(prism_template.PREFS_PATH):
        fill_cmd(last)
        return
    prism_menu(parent, button, new_cmd, fill_cmd, app=app)


def bind_prism_menu(app: "Any", parent: "Any", button: "Any", new_cmd: "Any",
                    fill_cmd: "Any") -> None:
    """Right-click on Prism…: always the menu (a new file, another template,
    "One click" turned off)."""
    def _menu(_e: "Any" = None) -> None:
        if str(button.cget("state")) != "disabled":
            prism_menu(parent, button, new_cmd, fill_cmd, app=app)
    for seq in right_click_sequences():
        button.bind(seq, _menu)


def last_prism_template(app: "Any") -> str:
    """The template filled last: this session's, else the one remembered."""
    path = getattr(app, "_prism_template_path", "") or ""
    if path and os.path.exists(path):
        return path
    return prism_template.load_last_template(prism_template.PREFS_PATH)


def ask_prism_template(app: "Any", parent: "Any") -> "Optional[str]":
    """The template to fill (a .pzfx saved from Prism), the last one offered."""
    last = last_prism_template(app)
    path = filedialog.askopenfilename(
        parent=parent, title="Choose the Prism template (.pzfx saved from Prism)",
        initialdir=os.path.dirname(last) if last else None,
        initialfile=os.path.basename(last) if last else None,
        filetypes=[("GraphPad Prism XML", "*.pzfx"), ("All files", "*.*")])
    if not path:
        return None
    app._prism_template_path = path
    prism_template.save_last_template(path, prism_template.PREFS_PATH)
    return path


def ask_filled_path(parent: "Any", template: str, base: str) -> "Optional[str]":
    """Where to write the filled template: '<base>_<template>.pzfx' next to
    the template by default, never the template itself."""
    stem = os.path.splitext(os.path.basename(template))[0]
    while True:
        path = filedialog.asksaveasfilename(
            parent=parent, title="Save the filled Prism file (the template is not changed)",
            defaultextension=".pzfx", initialdir=os.path.dirname(template) or None,
            initialfile=f"{base}_{stem}.pzfx",
            filetypes=[("GraphPad Prism", "*.pzfx"), ("All files", "*.*")])
        if not path:
            return None
        if os.path.normcase(os.path.abspath(path)) != os.path.normcase(os.path.abspath(template)):
            return path
        messagebox.showwarning("Prism template", "Choose another name: the template itself "
                               "is never overwritten.", parent=parent)


def _recording_key(app: "Any") -> "Optional[tuple]":
    """The recording a Compare segments setup belongs to (its file and
    channel, and the filtered signal array, not its peaks: rows typed stay
    with the recording when its peaks are edited). The file and channel
    are part of it because CPython reuses a freed array's id: two files of
    the same length could otherwise share a key. None without a signal."""
    sig = getattr(app, "_signal_flt", None)
    if sig is None:
        return None
    signal = getattr(app, "signal", None)
    path = getattr(signal, "filepath", None) or ""
    channel = getattr(signal, "channel", None)
    return (str(path), str(channel), id(sig), len(sig))


def _fmt_s(v: "Any") -> str:
    """A time in seconds for an entry or a message: millisecond precision,
    trailing zeros dropped ("1808.183", "2000", "0.5"). Unlike ``:g`` it
    keeps every digit before the point, so 12345.678 stays 12345.678."""
    s = f"{float(v):.3f}".rstrip("0").rstrip(".")
    return "0" if s in ("", "-0") else s


def _finite(v: "Any") -> "Optional[float]":
    if isinstance(v, bool):
        return None
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if np.isfinite(f) else None


def _cell(v: "Any") -> "Any":
    """A From / To cell: its number, else the text typed ("" for none)."""
    f = _finite(v)
    return f if f is not None else ("" if v is None else str(v))


def own_line_stripes(text: "tk.Text", tag: str = "stripe") -> None:
    """Give each line's end the zebra *tag* of the line itself. The rows are
    inserted as "\\n" + row, so a line's newline (the part that paints to
    the right edge) carried the next row's tags: a family header then showed
    the stripe of its first metric to the right of its title."""
    last = int(text.index("end-1c").split(".")[0])
    for ln in range(1, last):
        end = f"{ln}.end"
        text.tag_remove(tag, end)
        if tag in text.tag_names(f"{ln}.0"):
            text.tag_add(tag, end)


def normalize_compare_setup(raw: "Any") -> "Optional[dict]":
    """A Compare segments setup as saved in a session (or snapshot before a
    UI rebuild), checked: {"rows": [[label, from, to], ...] (1 to
    MAX_SEGMENTS, from / to a number or, typed but not valid, the text),
    "block_s" (text), "ref" (a segment index, PAIRWISE or PAIRS), "view"
    ("rr" / "hr" / "poincare"), "jitter" (bool), "run": the windows and block
    length of the comparison shown ({"rows": [[label, lo, hi]...],
    "block_s"}) or None, "ran": whether there is one, "stim": the Stim at
    entry, text, "" when empty, "colors": each row's colour, as chosen
    (normalize_segment_color: None automatic), one per row}. None when *raw*
    is not one (an older session: the tab keeps its defaults)."""
    if not isinstance(raw, dict):
        return None
    rows = []
    for r in raw.get("rows") or []:
        if isinstance(r, (list, tuple)) and len(r) == 3:
            rows.append(["" if r[0] is None else str(r[0]), _cell(r[1]), _cell(r[2])])
    rows = rows[:MAX_SEGMENTS]
    ref = raw.get("ref", 0)
    if isinstance(ref, bool) or not (
            (isinstance(ref, int) and 0 <= ref < MAX_SEGMENTS) or ref in (PAIRWISE, PAIRS)):
        ref = 0
    view = raw.get("view") if raw.get("view") in _VIEWS else "rr"
    blk = raw.get("block_s")
    if isinstance(blk, str):
        block_s = blk
    elif _finite(blk) is not None:
        block_s = _fmt_s(_finite(blk))
    else:
        block_s = f"{MouseECG.SEGMENT_BLOCK_S:g}"
    run = None
    rr = raw.get("run")
    if isinstance(rr, dict):
        r_rows: "list[list]" = []
        for r in rr.get("rows") or []:
            lo = _finite(r[1]) if isinstance(r, (list, tuple)) and len(r) == 3 else None
            hi = _finite(r[2]) if lo is not None else None
            if lo is None or hi is None or lo >= hi:
                r_rows = []
                break
            r_rows.append([str(r[0]), lo, hi])
        r_blk = _finite(rr.get("block_s"))
        if r_rows and len(r_rows) <= MAX_SEGMENTS and r_blk is not None and r_blk > 0:
            run = {"rows": r_rows, "block_s": r_blk}
    if not rows and run is None:
        return None
    if not rows:
        rows = [list(r) for r in run["rows"]]
    st_raw = raw.get("stim")
    if isinstance(st_raw, str):
        stim = st_raw.strip()
    else:
        stim = _fmt_s(_finite(st_raw)) if _finite(st_raw) is not None else ""
    raw_cols = raw.get("colors")
    raw_cols = list(raw_cols) if isinstance(raw_cols, (list, tuple)) else []
    colors = [normalize_segment_color(c) for c in raw_cols[:len(rows)]]
    colors += [None] * (len(rows) - len(colors))
    return {"rows": rows, "block_s": block_s, "ref": ref, "view": view,
            "jitter": bool(raw.get("jitter", True)), "ran": run is not None, "run": run,
            "stim": stim, "colors": colors}

# Plot card of the comparison (CTk units): the tachogram view's height, and
# the height of one row of Poincaré panels -- every panel keeps that size
# however many segments are compared (more rows instead of smaller panels).
_PLOT_CARD_H = 460
_YBAR_H = 26                       # CanvasSlot's Y-scale bar above the plot
_POINCARE_ROW_H = _PLOT_CARD_H - _YBAR_H
_POINCARE_ROW_GAP = 48              # between two rows of Poincaré panels
# Narrowest column that still gives a panel its full row-height size
# (the square plot plus its Y label and ticks).
_POINCARE_COL_W = 480
# One panel of the per-pair tachograms (Pairs mode), CTk units.
_TACHO_ROW_H = 260


def tachogram_groups(n: int, comparators: "Optional[list[Optional[int]]]" = None
                     ) -> "list[tuple[int, ...]]":
    """The segments each RR tachogram panel shows: in Pairs mode
    (comparators_reference == PAIRS) one panel per pair, (comparator,
    segment), and an odd segment left alone in its own; otherwise one panel
    with every segment, end to end."""
    if n <= 0:
        return []
    if comparators is not None and len(comparators) == n \
            and comparators_reference(comparators) == PAIRS:
        groups: "list[tuple[int, ...]]" = [(j, k) for j, k in comparison_pairs(comparators)]
        paired = {i for g in groups for i in g}
        groups += [(i,) for i in range(n) if i not in paired]
        return sorted(groups, key=lambda g: g[0])
    return [tuple(range(n))]


def draw_rr_tachograms(fig, segs: "list[dict]", colors: "list[str]",
                       comparators: "Optional[list[Optional[int]]]" = None,
                       names: "Optional[list[str]]" = None, quantity: str = "rr") -> list:
    """The RR tachograms (*quantity* "rr"), the HR tachograms ("hr": the
    instantaneous heart rate, 60000 / RR, bpm) or the breathing rate ("br":
    each breath's rate, faint, under the running median of 9 breaths, the
    breaths found on the Breathing tab) of *segs* on *fig*, one after
    the other (not
    superimposed): the segments of a panel placed end to end in their
    order in the tab (chosen there, whatever their start), a dashed line between them, each with its name, its
    real time span and its mean (dashed). In Pairs mode one panel per
    pair, stacked, sharing the RR scale so the pairs compare at a glance
    (the Y-scale bar and the wheel zoom then act on every panel). Returns
    the axes."""
    names = list(names) if names is not None else [str(s.get("label", "")) for s in segs]
    groups = tachogram_groups(len(segs), comparators)
    if not groups:
        return []
    if quantity == "br" and not any(len(s_.get("t_br", ())) for s_ in segs):
        ax = fig.add_subplot(111)
        ax.axis("off")
        ax.text(0.5, 0.5, NO_BREATHS, ha="center", va="center", fontsize=10,
                color=PLOT.get("muted", "#888"), transform=ax.transAxes)
        return [ax]
    axes = list(np.atleast_1d(fig.subplots(len(groups), 1, sharey=True, squeeze=False)).ravel())
    shown: "list[np.ndarray]" = []          # the values drawn, for the Y range
    for ax, grp in zip(axes, groups):
        style_axes(ax)
        # The order of the segments in the tab (▲ / ▼ there), not their start.
        order = list(grp)
        x0, gap, ticks = 0.0, None, []
        for n_, i in enumerate(order):
            s, c = segs[i], colors[i % len(colors)]
            if quantity == "br":
                t = np.asarray(s.get("t_br", ()), dtype=float)
                r = np.asarray(s.get("br_trend", ()), dtype=float)
            else:
                t, r = np.asarray(s["t_rr"], dtype=float), np.asarray(s["rr_ms"], dtype=float)
            if not (len(t) and len(r)):
                continue
            if quantity == "br":
                each = np.asarray(s.get("br_each", ()), dtype=float)
                if len(each) == len(t):
                    ax.plot(t - t[0] + x0, each, color=c, lw=0.5, alpha=0.25)
            if quantity == "hr":
                with np.errstate(divide="ignore", invalid="ignore"):
                    r = np.where(r > 0, 60000.0 / r, np.nan)
            span = float(t[-1] - t[0]) or 1.0
            gap = gap if gap is not None else 0.02 * span
            if n_ and ticks:
                ax.axvline(x0 - gap / 2, color=PLOT.get("muted", "#888"), lw=0.8, ls="--")
            x = t - t[0] + x0
            shown.append(r)
            ax.plot(x, r, color=c, lw=1.0, alpha=0.9, label=names[i])
            ax.hlines(float(np.nanmean(r)), x0, x0 + span, color=c, lw=1.0, ls="--", alpha=0.6)
            ax.text(x0 + span / 2, 1.0, f"{names[i]}  ({t[0]:.0f}–{t[-1]:.0f} s)",
                    transform=ax.get_xaxis_transform(), ha="center", va="bottom",
                    fontsize=8, color=c, clip_on=False)
            ticks.append((x0, t[0]))
            x0 += span + gap
        ax.set_ylabel({"hr": "HR (bpm)", "br": "Breaths / min"}.get(quantity, "RR (ms)"),
                      fontsize=9)
        if len(groups) > 1:
            ax.set_title(f"{names[grp[1]]} vs {names[grp[0]]}" if len(grp) == 2
                         else names[grp[0]], loc="left", fontsize=9, pad=14)
        if x0 > 0:
            ax.set_xlim(0, x0)
    for ax in axes:
        ax.set_xlabel("Time within each segment, segments end to end (s)", fontsize=9)
    _fit_tachogram_y(axes, shown)
    return axes


# A few points beyond the bulk (a missed or an extra beat, an artifact) no
# longer squash the tachograms: the Y range is that of 99 % of the values.
TACHO_Y_PCT = (0.5, 99.5)
TACHO_Y_PAD = 0.25          # of the bulk's range, each side: room for the tails


def _fit_tachogram_y(axes: list, shown: "list[np.ndarray]") -> None:
    """The panels' shared Y range around the bulk of *shown* (TACHO_Y_PCT,
    padded) when a few points reach far beyond it; those are said, and the
    Y-scale bar's Auto shows every point."""
    vals = np.concatenate([np.asarray(v, dtype=float) for v in shown]) if shown else np.array([])
    vals = vals[np.isfinite(vals)]
    if len(vals) < 20 or not axes:
        return
    lo, hi = np.percentile(vals, TACHO_Y_PCT)
    pad = TACHO_Y_PAD * max(hi - lo, 1e-9 + 0.02 * abs(hi))
    lo, hi = float(lo - pad), float(hi + pad)
    v_lo, v_hi = float(vals.min()), float(vals.max())
    # Only when the full range is clearly wider: a clean recording keeps
    # matplotlib's own range.
    if (v_hi - v_lo) <= 1.25 * (hi - lo):
        return
    axes[0].set_ylim(lo, hi)                  # shared by every panel
    n_off = int(((vals < lo) | (vals > hi)).sum())
    if n_off:
        axes[0].text(0.995, 0.97, f"{n_off} point{'s' if n_off != 1 else ''} off scale "
                     "(Y scale: Auto shows all)", transform=axes[0].transAxes,
                     ha="right", va="top", fontsize=7, color=PLOT.get("muted", "#888"),
                     bbox=dict(boxstyle="round,pad=0.2", fc=PLOT.get("axes", "white"),
                               ec="none", alpha=0.8), zorder=10)


# ── Group Poincaré (the group table the Group tab uses) ──────────────────


def _refresh_group_card(app: "Any") -> None:
    """The group Poincaré card brought up to date, when the app has one."""
    refresh = getattr(app, "_compare_group_refresh", None)
    if callable(refresh):
        refresh()

# The two sheets the group Poincaré needs: the TimeCourse sheet of a big
# table took most of the 1.5 s of reading it whole.
_GROUP_SHEETS = ("Animals", "Group")
_GROUP_FIG_SIZE = (14.0, 4.3)
_GROUP_PLOT_H = 430


def segment_choices(seg: "pd.DataFrame") -> "list[tuple[str, str]]":
    """(tag, shown) of each segment of a group table's Group sheet: 'Pre ·
    Baseline' when the group's label is not the tag."""
    from ecg.io.group_stats import segment_labels, segment_tags
    out = []
    for tag in segment_tags(seg):
        label = segment_labels(seg, tag)[0]
        out.append((tag, f"{tag} · {label}" if label and label != tag else tag))
    return out


def segment_color(i: int) -> str:
    """The colour of the *i*-th segment of a comparison (the first, the
    reference, blue): the tachograms, the table and the group Poincaré. Read
    at call time from the chart palette (theme.CHART: Classic is blue,
    orange, green, purple, teal, red), so a theme change applies."""
    return CHART[f"seg{i % 6}"]


def block_stats_text(cmps: "list[dict]", pairs: "list[tuple[int, int]]",
                     names: "list[str]") -> str:
    """The descriptive block statistics of a comparison, short (the block
    means themselves are rows of the table): one entry per pair, "Post vs
    Pre p = 0.0076 (n = 59 / 60 blocks)", then why they are descriptive."""
    if not cmps:
        return ""
    parts = []
    for c, (j, k) in zip(cmps, pairs):
        p = c.get("metrics", {}).get("hr_mean", {}).get("p_descriptive")
        p_txt = f"p = {p:.2g}" if p is not None else "p: too few blocks (≥ 3 each)"
        parts.append(f"{names[k]} vs {names[j]} {p_txt} "
                     f"(n = {c.get('n_blocks_a')} / {c.get('n_blocks_b')} blocks)")
    block_s = cmps[0].get("block_s")
    head = (f"HR, {block_s:g} s block means, descriptive Mann-Whitney: "
            if isinstance(block_s, (int, float)) else "HR block means, descriptive Mann-Whitney: ")
    return (head + "  ·  ".join(parts)
            + "\nDescriptive only: the blocks of one recording are not independent "
              "replicates (the animal is the unit). Test across animals in the Group tab.")


# Colours of the chart palette a segment can take (CHART["seg0"..]).
SEG_PALETTE_N = 6
_HEX_RE = re.compile(r"#[0-9a-f]{6}")


def normalize_segment_color(v: "Any") -> "Optional[str]":
    """A segment's colour as chosen: "segK" (a colour of the chart palette,
    so a theme change applies), "#rrggbb" (a colour of its own) or None
    (automatic: from its place). Anything else, None."""
    if not isinstance(v, str):
        return None
    s = v.strip().lower()
    if re.fullmatch(rf"seg[0-{SEG_PALETTE_N - 1}]", s) or _HEX_RE.fullmatch(s):
        return s
    return None


def segment_color_slots(specs: "list[Optional[str]]") -> "list[str]":
    """Each segment's colour, none left automatic: a chosen one stays; an
    automatic one takes the first palette colour no other segment chose
    (none chosen: blue, orange, green... by place, as before)."""
    specs = [normalize_segment_color(s) for s in specs]
    taken = {s for s in specs if s and s.startswith("seg")}
    free = iter([f"seg{k}" for k in range(SEG_PALETTE_N) if f"seg{k}" not in taken])
    return [s if s else next(free, f"seg{i % SEG_PALETTE_N}") for i, s in enumerate(specs)]


def color_value(spec: "Optional[str]", i: int = 0) -> str:
    """The colour of *spec* (normalize_segment_color) now, read from the
    chart palette for "segK"; None, the colour of place *i*."""
    spec = normalize_segment_color(spec)
    if spec is None:
        return segment_color(i)
    return CHART[spec] if spec.startswith("seg") else spec


def segment_colors(specs: "list[Optional[str]]") -> "list[str]":
    """The colours of segments whose choices are *specs* (segment_color_slots)."""
    return [color_value(s, i) for i, s in enumerate(segment_color_slots(specs))]


def group_poincare_data(sheets: "dict", a: str, b: str, leave_out: bool = True,
                        by: "Optional[str]" = None) -> "tuple[pd.DataFrame, dict]":
    """The rows of the Group sheet the group Poincaré of A → B draws, with
    the Group tab's rules: unticked animals out; with *by* (the Group tab's
    By: group or sex; None, no groups) the animals without a group or sex
    out, as there; with *leave_out* the rows to check (quality alert,
    subject on several rows, another template or duration:
    ecg.io.group_stats.check_rows) out too; then the animals with a mean RR,
    SD1 and SD2 for both segments. And the counts left out ({"unticked": n,
    "ungrouped": n, "to_check": n, "pooled": bool}). When no ticked animal
    has a group (or a sex) at all, every ticked animal is drawn ("pooled"
    True): the Group tab then asks for groups or No groups, but the Poincaré
    of all the animals is still worth seeing here. ValueError when no animal
    is ticked."""
    from ecg.io import group_compare as gc
    from ecg.io import group_data as gd
    from ecg.io.group_stats import check_rows
    from ecg.ui.group_figure import poincare_rows
    df = sheets[gd.SHEET_SEGMENTS].reset_index(drop=True)
    animals = gd.animals_frame(sheets)
    by = by or gc.BY_NONE
    gmap, _order, _notes = gc.animal_groups(animals, by)
    pooled = False
    if not gmap and by != gc.BY_NONE:
        gmap, _order, _notes = gc.animal_groups(animals, gc.BY_NONE)
        pooled = bool(gmap)
    gc._need_animals(gmap, gc.BY_NONE, animals)
    keys = list(zip(df["subject"].astype(str), df["file"].astype(str)))
    in_table = set(keys)
    ticked = {(str(r["subject"]), str(r["file"])) for _, r in animals.iterrows()
              if bool(r["use"])}
    unticked = sum(1 for _, r in animals.iterrows() if not bool(r["use"])
                   and (str(r["subject"]), str(r["file"])) in in_table)
    ungrouped = sum(1 for k in ticked & in_table if k not in gmap)
    # A row merely without one of the two segments is not "to check": it
    # simply has nothing to draw.
    doubtful = {(c.subject, c.file) for c in check_rows(df, a, b)
                if not c.ok and not all(p.startswith("no segment") for p in c.problems)}
    used = [k in gmap for k in keys]
    keep = [u and not (leave_out and k in doubtful) for u, k in zip(used, keys)]
    # Counted only when it had something to draw: a row with a quality alert
    # on A and no B is not drawn either way.
    to_check = 0
    if leave_out:
        out_rows = df.loc[[u and k in doubtful for u, k in zip(used, keys)]]
        to_check = len(poincare_rows(out_rows, a, b))
    return poincare_rows(df.loc[keep], a, b), {"unticked": unticked, "ungrouped": ungrouped,
                                               "to_check": to_check, "pooled": pooled}


class CompareSegmentsMixin:
    """ECGApp Compare Segments tab."""

    # ════════════════════════════════════════════════════════
    #  COMPARE SEGMENTS
    # ════════════════════════════════════════════════════════

    # Rows of the Compare Segments table and export: (key in the
    # compute_segment_stats / compare_segments dict, label, unit). Mean HR
    # is 60000 / mean NN; the block rows are the non-pseudo-replicated
    # summary the descriptive comparison is based on.
    _SEGMENT_TABLE_METRICS: "list[tuple[str, str, str]]" = [
        ("n_beats",       "Beats",                      ""),
        ("duration_s",    "Duration",                   "s"),
        ("n_blocks",      "Blocks used (n)",            ""),
        ("hr_block_mean", "HR, mean of block means",    "bpm"),
        ("hr_block_sd",   "HR, SD of block means",      "bpm"),
        ("hr_mean",       "Mean HR (60000/mean NN)",    "bpm"),
        ("hr_sd",         "Instantaneous HR SD",        "bpm"),
        ("hr_min",        "Min inst. HR (2nd %ile)",    "bpm"),
        ("hr_max",        "Max inst. HR (98th %ile)",   "bpm"),
        ("rr_mean",       "Mean RR",                    "ms"),
        ("rr_sd",         "RR SD",                      "ms"),
        ("rr_cv",         "RR CV",                      "%"),
        ("sdnn",          "SDNN",                       "ms"),
        ("rmssd",         "RMSSD",                      "ms"),
        ("pnn6",          "pNN6",                       "%"),
        ("lf",            "LF power",                   "ms²"),
        ("hf",            "HF power",                   "ms²"),
        ("lf_nu",         "LF (n.u.)",                  "%"),
        ("hf_nu",         "HF (n.u.)",                  "%"),
        ("lf_hf",         "LF/HF",                      ""),
        ("sd1",           "Poincaré SD1",               "ms"),
        ("sd2",           "Poincaré SD2",               "ms"),
        ("sd_ratio",      "SD1/SD2",                    ""),
    ]
    # Shown once the recording's intervals are measured (Morphology &
    # Intervals, or by the Compare run itself): median of the rows whose R
    # peak is in the segment. Amplitudes from the PR baseline, in the
    # recording's units; the T one only while QT is reported
    # (segment_interval_metrics).
    _SEGMENT_INTERVAL_METRICS: "list[tuple[str, str, str]]" = [
        ("pr_median",     "PR (median)",                "ms"),
        ("qrs_median",    "QRS (median)",               "ms"),
        ("p_amp",         "P amplitude (median)",       "signal units"),
        ("r_amp",         "R amplitude (median)",       "signal units"),
        ("s_amp",         "S amplitude (median)",       "signal units"),
        ("j_amp",         "J wave amplitude (median)",  "signal units"),
        ("t_amp",         "T amplitude (median)",       "signal units"),
    ]

    def _open_compare_segments(self: ECGApp) -> None:
        """Show the Compare Segments tab (Ctrl+M, Time course > Autonomic)."""
        self.tabs.set(TAB_COMPARE)
        self._refresh_compare_tab()

    def _build_tab_compare(self: ECGApp) -> None:
        page = self.tabs.tab(TAB_COMPARE)
        page.grid_rowconfigure(0, weight=1)
        page.grid_columnconfigure(0, weight=1)
        self._compare_holder = ctk.CTkScrollableFrame(
            page, fg_color=BG, corner_radius=0, scrollbar_button_color=BORDER,
            scrollbar_button_hover_color=BORDER2)
        self._compare_holder.grid(row=0, column=0, sticky="nsew")
        autohide_scrollbar(self._compare_holder)
        self._compare_built_for = None
        self._refresh_compare_tab()

    def _compare_signature(self: ECGApp) -> "Optional[tuple]":
        """What the tab was built from: the recording and its peaks (the
        annotations / events no longer place anything in it). None without
        peaks."""
        if self._signal_flt is None or self._rpeaks_ok is None or self._fs is None:
            return None
        rp = self._rpeaks_ok
        return (id(self._signal_flt), len(self._signal_flt), float(self._fs),
                len(rp), int(np.sum(rp)) if len(rp) else 0)

    def _current_comparison(self: ECGApp) -> "Optional[ComparisonResult]":
        """The last Compare segments result, None when there is none or the
        recording or its peaks changed since (the main exports
        never write a comparison of other peaks)."""
        res = getattr(self.analysis, "last_comparison", None)
        if res is None:
            return None
        basis = getattr(self.analysis, "last_comparison_basis", None)
        if basis is None or basis != self._compare_signature():
            return None
        # Intervals measured since: the run lacks their PR / QRS.
        ivl = (getattr(self.analysis, "results", None) or {}).get("intervals")
        if ivl is not getattr(self.analysis, "last_comparison_intervals", None):
            return None
        # Another LF band chosen since.
        if res.lf_band and tuple(res.lf_band) != tuple(self._get_freq_bands()[1]):
            return None
        return res

    def _refresh_compare_tab(self: ECGApp) -> None:
        """Build the tab's content for the current recording, unless it is
        already built for it (the windows typed in then stay)."""
        holder = getattr(self, "_compare_holder", None)
        if holder is None:
            return
        sig = self._compare_signature()
        if sig is not None and sig == self._compare_built_for:
            _refresh_group_card(self)           # the table or the pair may have changed
            return
        # Built already for no recording: opening the tab again must not
        # destroy and rebuild it (a visible flash, and the group card's
        # table read again each time).
        if (sig is None and getattr(self, "_compare_built_empty", False)
                and self._compare_built_for is None and holder.winfo_children()):
            _refresh_group_card(self)
            return
        # The rows typed for this recording survive a rebuild for its new
        # peaks (not the comparison: it rests on the old ones), unless a
        # session / UI rebuild left a setup to apply instead.
        key = _recording_key(self)
        getter = getattr(self, "_compare_setup_getter", None)
        old_key = getattr(self, "_compare_setup_key", None)
        self._compare_setup_getter = None
        pend = getattr(self, "_compare_pending_setup", None)
        if (getter is not None and sig is not None and key is not None and old_key == key
                and (pend is None or pend[0] != key)):
            try:
                carried = getter()
                carried["run"] = None
                self._compare_pending_setup = (key, carried)
            except Exception as exc:        # widgets already destroyed (UI rebuild)
                log.debug("compare rows not carried over: %s", exc)
        for child in holder.winfo_children():
            child.destroy()
        self._compare_built_for = sig
        self._compare_built_empty = sig is None
        if sig is None:
            ctk.CTkLabel(holder, text="Open a file and detect the peaks to compare segments "
                                      "(the Group tab works without one).",
                         font=FONT_LABEL, text_color=MUTED).pack(pady=(60, 40))
        else:
            self._build_compare_segments(holder)
        self._build_group_pointer(holder)

    def _compare_setup_snapshot(self: ECGApp) -> "Optional[dict]":
        """The Compare segments setup of the current recording, for Save
        Session and a UI rebuild: the one waiting to be applied (a restored
        session, the tab not built since), else the tab's as typed. None
        when the tab holds nothing for this recording."""
        key = _recording_key(self)
        if key is None:
            return None
        pend = getattr(self, "_compare_pending_setup", None)
        if pend is not None and pend[0] == key:
            return normalize_compare_setup(pend[1])
        getter = getattr(self, "_compare_setup_getter", None)
        if getter is not None and getattr(self, "_compare_setup_key", None) == key:
            try:
                return normalize_compare_setup(getter())
            except Exception as exc:
                log.debug("compare setup snapshot failed: %s", exc, exc_info=True)
        return None

    def _restore_compare_setup(self: ECGApp, raw: "Any") -> None:
        """Apply a saved setup (rows, block, reference, view, jitter) to the
        tab, re-running the comparison it showed: now when the tab is open,
        else when it is next built for this recording. *raw* None or invalid
        (an older session): nothing is restored."""
        setup = normalize_compare_setup(raw)
        key = _recording_key(self)
        if setup is None or key is None:
            self._compare_pending_setup = None
            return
        self._compare_pending_setup = (key, setup)
        self._compare_built_for = None          # rebuilt for it, open or next opened
        try:
            is_open = self.tabs.get() == TAB_COMPARE
        except Exception:
            is_open = False
        if is_open:
            self._refresh_compare_tab()

    def _build_compare_segments(self: ECGApp, win) -> None:
        """The comparison inside *win* (the tab's frame): 1 to MAX_SEGMENTS
        windows typed in, their metric table (Δ % against a chosen reference segment, or each against
        the previous one; the first by default), RR tachograms or Poincaré plots, the
        quality of each, the export and the group table. The stats run on a
        background thread."""
        sig    = self._signal_flt
        rp     = self._rpeaks_ok.copy()
        fs     = self._fs
        dur    = float(len(sig)) / fs
        vlf, lf, hf = self._get_freq_bands()
        sub    = self.ent_subject.get().strip() if self.ent_subject else "subject"
        tip    = self._bind_hover_tip
        built_for = self._compare_built_for     # the state rp / sig come from

        def _subject() -> str:
            """The Subject ID as it is now (it may be typed after the tab was built)."""
            return self.ent_subject.get().strip() if self.ent_subject else ""

        def _sex() -> str:
            """The Sex entry as it is now (M / F / '')."""
            ent = getattr(self, "ent_sex", None)
            return normalise_sex(ent.get()) if ent is not None else ""

        def _section(title: str, note: str = "", first: bool = False
                     ) -> "tuple[ctk.CTkFrame, ctk.CTkFrame]":
            """A white card titled *title* (the pages' card: 1 px border,
            16 px inside), across the page (*first*: the top one, under the
            page's top padding); returns its header, for what sits by the
            title, and its body."""
            card = ctk.CTkFrame(win, **card_style())
            card.pack(fill="x", padx=PAGE_PAD_X, pady=(PAGE_PAD_Y if first else 0, PAGE_GAP))
            body = ctk.CTkFrame(card, fg_color="transparent")
            body.pack(fill="both", expand=True, padx=CARD_PAD, pady=(CARD_PAD - 4, CARD_PAD))
            hdr_ = ctk.CTkFrame(body, fg_color="transparent")
            hdr_.pack(fill="x", pady=(0, SPACE_M))
            ctk.CTkLabel(hdr_, text=title.upper(), font=FONT_SECTION_HDR,
                         text_color=MUTED).pack(side="left")
            if note:
                ctk.CTkLabel(hdr_, text=note, font=FONT_SMALL,
                             text_color=MUTED).pack(side="left", padx=(SPACE_M, 0))
            return hdr_, body

        # ── Segments: 1 to MAX_SEGMENTS rows ──────────────────────────────
        _h, seg_card = _section("Segments", f"Δ % against the first unless chosen in Results"
                                            f"  ·  {sub}  ·  "
                                            f"{dur:.1f} s  ·  {len(rp)} peaks", first=True)
        # ── Configurations relative to the stimulus (one row) ─────────────
        # Saved from the rows of one animal as offsets from its stim time,
        # applied to another at its own stim time (segment_plan).
        cfg_bar = ctk.CTkFrame(seg_card, fg_color="transparent")
        cfg_bar.pack(fill="x", pady=(0, SPACE_S))
        ctk.CTkLabel(cfg_bar, text="Stim at (s):", font=FONT_SMALL,
                     text_color=MUTED).pack(side="left")
        ent_stim = ctk.CTkEntry(cfg_bar, width=80, placeholder_text="e.g. 1803",
                                **input_style())
        ent_stim.pack(side="left", padx=(4, SPACE_S))
        # The keys chosen to be ignored (Annotations > Suggest from
        # channels…) are left out of the list; nothing is, by default.
        from ecg.io import marker_prefs
        _sig = getattr(self, "signal", None)
        _markers = marker_prefs.keep_markers(
            getattr(_sig, "markers", None) or {}, getattr(_sig, "marker_codes", None) or {},
            marker_prefs.load_ignored_keys())
        _anns: "list[dict]" = []
        _stim_opts: "dict[str, tuple[float, StimRule]]" = {}
        # How the time in Stim at was found (kept by Save as… while it is
        # still the time shown): {"rule": StimRule, "t": s} or empty.
        _picked: "dict[str, Any]" = {}
        cb_marker = ctk.CTkComboBox(cfg_bar, width=240, state="readonly", values=[],
                                    **combo_style())
        cb_marker.set(_MARKER_PROMPT)
        tip(cb_marker, "The annotations of this recording, then the markers of the Spike2 "
                       "file (the first pulse of each train, ×n: its number of pulses): "
                       "choosing one puts its time in Stim at. A configuration saved "
                       "after that remembers it and finds the stim the same way in the "
                       "next recording (e.g. the 1st “Stim” annotation).")

        def _refresh_stim_choices() -> None:
            """The picker from the annotations as they are now (an
            annotation added after the tab was built is listed); hidden
            when there is neither an annotation nor a marker."""
            _anns[:] = list(getattr(getattr(self, "analysis", None), "annotations", None)
                            or [])
            _stim_opts.clear()
            _stim_opts.update((text, (t, rule))
                              for text, t, rule in stim_choices(_anns, _markers))
            try:
                cb_marker.configure(values=list(_stim_opts))
                cb_marker.set(_MARKER_PROMPT)
                if _stim_opts and not cb_marker.winfo_manager():
                    cb_marker.pack(side="left", padx=(0, SPACE_M), after=ent_stim)
                elif not _stim_opts and cb_marker.winfo_manager():
                    cb_marker.pack_forget()
            except tk.TclError:             # the tab was rebuilt meanwhile
                pass

        _refresh_stim_choices()
        self._compare_refresh_stim = _refresh_stim_choices
        ctk.CTkLabel(cfg_bar, text="Configuration:", font=FONT_SMALL,
                     text_color=MUTED).pack(side="left", padx=(SPACE_S, 4))
        cb_cfg = ctk.CTkComboBox(cfg_bar, width=220, state="readonly", values=[_NO_CONFIG],
                                 **combo_style())
        cb_cfg.pack(side="left", padx=(0, SPACE_S))
        btn_cfg_apply = ctk.CTkButton(cfg_bar, text="Apply", width=0,
                                      **button_style("secondary"))
        btn_cfg_apply.pack(side="left", padx=(0, SPACE_XS))
        btn_cfg_save = ctk.CTkButton(cfg_bar, text="Save as…", width=0,
                                     **button_style("secondary"))
        btn_cfg_save.pack(side="left", padx=(0, SPACE_XS))
        btn_cfg_del = ctk.CTkButton(cfg_bar, text="Delete", width=0,
                                    **button_style("secondary"))
        btn_cfg_del.pack(side="left")
        lbl_cfg = ctk.CTkLabel(cfg_bar, text="", font=FONT_SMALL, text_color=MUTED,
                               anchor="w", justify="left")
        lbl_cfg.pack(side="left", fill="x", expand=True, padx=(SPACE_M, 0))
        tip(ent_stim, "Time of the stimulus in this recording (s). A configuration is "
                      "saved as offsets from it and applied at the stim time typed here.")
        tip(cb_cfg, "Your saved configurations: the windows as offsets from the stimulus.")
        tip(btn_cfg_apply, "Fill the rows with the chosen configuration, placed at Stim at.")
        tip(btn_cfg_save, "Save the rows below as a configuration, relative to Stim at.")
        tip(btn_cfg_del, "Delete the chosen configuration.")
        _cfgs: "dict[str, Any]" = {}

        def _cfg_say(text: str, color: "Any" = None) -> None:
            lbl_cfg.configure(text=text, text_color=MUTED if color is None else color)

        def _cfg_refresh(select: "Optional[str]" = None) -> None:
            """The saved configurations in the selector (*select* chosen,
            else the one shown when it still exists, else the first)."""
            try:
                temps = user_templates(_templates_path())
            except Exception as exc:
                log.warning("configurations not read: %s", exc)
                temps = []
            _cfgs.clear()
            _cfgs.update((t.name, t) for t in temps)
            names = list(_cfgs) or [_NO_CONFIG]
            cb_cfg.configure(values=names)
            shown = cb_cfg.get()
            cur = select if select in _cfgs else (shown if shown in _cfgs else names[0])
            cb_cfg.set(cur)
            for b in (btn_cfg_apply, btn_cfg_del):
                b.configure(state="normal" if _cfgs else "disabled")

        def _stim_value() -> "Optional[float]":
            """Stim at as a number (None: empty); ValueError when not one."""
            text = ent_stim.get().strip().replace(",", ".")
            if not text:
                return None
            v = float(text)
            if not np.isfinite(v):
                raise ValueError(text)
            return v

        def _set_stim(v: float) -> None:
            ent_stim.delete(0, "end")
            ent_stim.insert(0, _fmt_s(v))

        def _on_marker_pick(choice: str) -> None:
            opt = _stim_opts.get(choice)
            if opt is None:
                return
            t, rule = opt
            _set_stim(t)
            _picked.clear()
            _picked.update(rule=rule, t=t)
            _cfg_say(f"Stim at {_fmt_s(t)} s: {describe_rule(rule)}")

        def _picked_rule() -> "Optional[StimRule]":
            """The rule of the last pick when Stim at still shows its time."""
            try:
                v = _stim_value()
            except ValueError:
                return None
            if not _picked or v is None or abs(v - _picked["t"]) > 1e-3:
                return None
            return _picked["rule"]

        def _stim_from_config(t: "Any", quiet: bool = False) -> "Optional[float]":
            """Stim at set from the rule of configuration *t* (its
            annotation or marker in this recording); the time, or None
            when *t* has no rule or this recording lacks it (said unless
            *quiet*)."""
            rule = getattr(t, "stim", None)
            if rule is None:
                return None
            found = find_stim(rule, _anns, _markers)
            if found is None:
                if not quiet:
                    _cfg_say(f"⚠  '{t.name}' looks for {describe_rule(rule)}: not in this "
                             "recording. Type Stim at or pick it", ORANGE)
                return None
            _set_stim(found)
            _picked.clear()
            _picked.update(rule=rule, t=found)
            if not quiet:
                _cfg_say(f"Stim at {_fmt_s(found)} s: {describe_rule(rule)} "
                         f"(from '{t.name}'). Apply to place the windows")
            return found

        def _on_cfg_pick(name: str) -> None:
            t = _cfgs.get(name)
            if t is not None:
                _stim_from_config(t)

        cb_marker.configure(command=_on_marker_pick)

        def _cfg_apply() -> None:
            t = _cfgs.get(cb_cfg.get())
            if t is None:
                _cfg_say("⚠  Choose a saved configuration", RED)
                return
            try:
                stim = _stim_value()
            except ValueError:
                _cfg_say("⚠  Stim at: not a number", RED)
                return
            if stim is None:
                stim = _stim_from_config(t, quiet=True)
            if stim is None:
                rule = getattr(t, "stim", None)
                _cfg_say(f"⚠  Not in this recording: {describe_rule(rule)}. Type Stim at (s)"
                         if rule is not None else
                         "⚠  Type the stim time in Stim at (s) first", RED)
                return
            res_w = apply_config(t, stim, dur)
            _set_rows([(w.label, w.lo, w.hi) for w in res_w])
            out = [w.label for w in res_w if w.clamped and not w.hi > w.lo]
            cut = [w.label for w in res_w if w.clamped and w.hi > w.lo]
            if out or cut:
                parts = []
                if out:
                    parts.append("outside: " + ", ".join(out))
                if cut:
                    parts.append("cut to fit: " + ", ".join(cut))
                _cfg_say(f"⚠  '{t.name}' at {_fmt_s(stim)} s, recording {dur:.1f} s — "
                         + "; ".join(parts), RED if out else ORANGE)
            else:
                _cfg_say(f"✓  '{t.name}' applied at {_fmt_s(stim)} s", GREEN)

        def _cfg_save() -> None:
            try:
                rows = _read_rows()
            except ValueError as exc:
                _cfg_say(f"⚠  {exc}", RED)
                return
            bad = [i + 1 for i, (_l, lo, hi) in enumerate(rows) if not hi > lo]
            if bad:
                _cfg_say(f"⚠  Segment {bad[0]}: start ≥ end", RED)
                return
            try:
                stim = _stim_value()
            except ValueError:
                _cfg_say("⚠  Stim at: not a number", RED)
                return
            if stim is None:
                guess = default_stim(rows)
                if guess is None:
                    _cfg_say("⚠  Type the stim time in Stim at (s): the windows are "
                             "saved relative to it", RED)
                    return
                post = next(lb for lb, _lo, _hi in rows
                            if lb.strip().lower().startswith("post"))
                if not messagebox.askyesno(
                        "Stim time",
                        f"Stim at is empty. Use {_fmt_s(guess)} s, the start of '{post}', "
                        "as the stim time?", parent=win):
                    _cfg_say("Type the stim time in Stim at (s), then Save as… again")
                    return
                stim = guess
                _set_stim(stim)
            shown = cb_cfg.get()
            name = (ask_config_name(win, shown if shown in _cfgs else "") or "").strip()
            if not name:
                return
            if name in _cfgs and not messagebox.askyesno(
                    "Save configuration", f"Replace the configuration '{name}'?",
                    parent=win):
                return
            rule = _picked_rule()
            try:
                save_template(config_from_rows(name, rows, stim, rule), _templates_path())
            except (ValueError, OSError) as exc:
                _cfg_say(f"⚠  Not saved: {exc}", RED)
                return
            _cfg_refresh(select=name)
            found = (f"; the stim is {describe_rule(rule)} in the next recordings"
                     if rule is not None else "")
            _cfg_say(f"✓  '{name}' saved: {len(rows)} window(s) relative to the stim "
                     f"({_fmt_s(stim)} s here){found}", GREEN)

        def _cfg_delete() -> None:
            name = cb_cfg.get()
            if name not in _cfgs:
                return
            if not messagebox.askyesno("Delete configuration",
                                       f"Delete the configuration '{name}'? "
                                       "This cannot be undone.", parent=win):
                return
            try:
                delete_template(name, _templates_path())
            except OSError as exc:
                _cfg_say(f"⚠  Not deleted: {exc}", RED)
                return
            _cfg_refresh()
            _cfg_say(f"'{name}' deleted")

        btn_cfg_apply.configure(command=_cfg_apply)
        btn_cfg_save.configure(command=_cfg_save)
        btn_cfg_del.configure(command=_cfg_delete)
        cb_cfg.configure(command=_on_cfg_pick)
        _cfg_refresh()
        # A new recording: Stim at found by the chosen configuration's rule
        # (a restored setup puts its own Stim at back afterwards).
        if not ent_stim.get().strip() and _cfgs.get(cb_cfg.get()) is not None:
            _stim_from_config(_cfgs[cb_cfg.get()])

        rows_frame = ctk.CTkFrame(seg_card, fg_color="transparent")
        rows_frame.pack(fill="x")
        seg_rows: "list[dict]" = []
        # "ref": what the Δ % are against, kept across runs -- a segment index,
        # PAIRWISE or PAIRS (segment_plan.reference_comparators).
        # "run": the windows and block length of the comparison shown.
        # "colors": the colour of each segment shown (segment_color_slots),
        # from its row's choice at the run; a choice made since follows.
        _state: "dict[str, Any]" = {"segs": None, "cmps": None, "flags": None, "ref": 0,
                                    "run": None, "inflight": None, "colors": None}

        def _seg_colors() -> "list[str]":
            """The colours of the segments shown, read now (theme)."""
            return segment_colors(_state["colors"] or [None] * len(_state["segs"] or ()))

        def _read_rows() -> "list[tuple[str, float, float]]":
            out = []
            for i, r in enumerate(seg_rows):
                try:
                    lo, hi = float(r["lo"].get()), float(r["hi"].get())
                except ValueError:
                    raise ValueError(f"segment {i + 1}: invalid time") from None
                out.append((r["lbl"].get().strip() or f"Segment {chr(65 + i)}", lo, hi))
            return out

        def _set_rows(values: "list[tuple]") -> None:
            """The rows (label, from, to[, colour]) in place of those shown."""
            for r in seg_rows:
                r["frame"].destroy()
            seg_rows.clear()
            for v in values[:MAX_SEGMENTS]:
                _add_row(*v[:3], color=v[3] if len(v) > 3 else None)
            _refresh_add_btn()
            _refresh_rows()

        def _rows_as_typed(pin: bool = True) -> "list[tuple]":
            """The rows as typed (an entry not (yet) a number stays as it
            is), each with its colour -- with *pin*, the one it shows now,
            so that moving or removing a row does not recolour the others."""
            specs = [r["color"] for r in seg_rows]
            if pin:
                specs = segment_color_slots(specs)
            return [(x["lbl"].get(), x["lo"].get(), x["hi"].get(), c)
                    for x, c in zip(seg_rows, specs)]

        def _refresh_rows() -> None:
            """Each row's swatch in its colour now, its ▲ / ▼ usable when it
            can move."""
            cols = segment_colors([r["color"] for r in seg_rows])
            n = len(seg_rows)
            # Not while a comparison is computed: its result lands in the
            # order of the rows it was started from.
            busy = _state["inflight"] is not None
            for i, (r, c) in enumerate(zip(seg_rows, cols)):
                r["swatch"].configure(text_color=c)
                r["up"].configure(state="normal" if i > 0 and not busy else "disabled")
                r["down"].configure(state="normal" if i < n - 1 and not busy else "disabled")

        def _remove_row(r: dict) -> None:
            if len(seg_rows) <= 1:
                return
            k = seg_rows.index(r)
            values = _rows_as_typed()
            del values[k]
            _set_rows(values)

        def _shown_follows_rows() -> bool:
            """Whether the comparison shown is of these rows, one segment a
            row (no row added or removed since, none being computed)."""
            return (bool(_state["segs"]) and _state["inflight"] is None
                    and len(_state["segs"]) == len(seg_rows))

        def _move_row(k: int, d: int) -> None:
            """Row *k* one place up (*d* -1) or down (+1), keeping its colour;
            the comparison shown follows, not recomputed."""
            j = k + d
            if (_state["inflight"] is not None
                    or not (0 <= k < len(seg_rows) and 0 <= j < len(seg_rows))):
                return
            values = _rows_as_typed()
            values[k], values[j] = values[j], values[k]
            follows = _shown_follows_rows()
            _set_rows(values)
            if follows:
                order = list(range(len(values)))
                order[k], order[j] = order[j], order[k]
                _reorder_shown(order)

        def _set_row_color(k: int, spec: "Optional[str]") -> None:
            """Row *k* in the colour *spec* (normalize_segment_color; None
            automatic); the table, plots and group Poincaré follow."""
            if not 0 <= k < len(seg_rows):
                return
            seg_rows[k]["color"] = normalize_segment_color(spec)
            _refresh_rows()
            if _shown_follows_rows():
                _state["colors"] = segment_color_slots([r["color"] for r in seg_rows])
                res_ = self.analysis.last_comparison
                if res_ is not None and res_.segs is _state["segs"]:
                    res_.colors = list(_state["colors"])
                _render_comparison()
                _redraw_plot()
                _refresh_group_card(self)
        self._compare_set_row_color = _set_row_color
        self._compare_move_row = _move_row

        def _color_menu(r: dict, event: "Any" = None) -> None:
            """The colours a row can take: the palette's, one of its own, or
            automatic (by its place)."""
            k = seg_rows.index(r)
            cur = r["color"]
            menu = tk.Menu(r["frame"], tearoff=0)
            for p in range(SEG_PALETTE_N):
                spec = f"seg{p}"
                c = CHART[spec]
                menu.add_command(label=("✓ " if cur == spec else "    ") + f"■  Colour {p + 1}",
                                 foreground=c, activeforeground=c,
                                 command=lambda sp=spec: _set_row_color(k, sp))
            menu.add_separator()

            def _custom() -> None:
                from tkinter import colorchooser
                init = color_value(segment_color_slots([x["color"] for x in seg_rows])[k], k)
                got = colorchooser.askcolor(color=init, parent=win,
                                            title=f"Colour of segment {k + 1}")
                if got and got[1]:
                    _set_row_color(k, got[1])
            menu.add_command(label=("✓ " if cur and cur.startswith("#") else "    ")
                             + "Other colour…", command=_custom)
            menu.add_command(label=("✓ " if cur is None else "    ") + "Automatic",
                             command=lambda: _set_row_color(k, None))
            w = r["swatch"]
            try:
                menu.tk_popup(w.winfo_rootx(), w.winfo_rooty() + w.winfo_height())
            finally:
                menu.grab_release()

        def _add_row(label: str, lo: "Any", hi: "Any", color: "Optional[str]" = None) -> None:
            f = ctk.CTkFrame(rows_frame, fg_color="transparent")
            f.pack(fill="x", pady=2)
            r: dict = {"frame": f, "color": normalize_segment_color(color)}
            up_b = ctk.CTkButton(f, text="▲", width=22, command=lambda: _move_row(
                seg_rows.index(r), -1), **button_style("secondary"))
            dn_b = ctk.CTkButton(f, text="▼", width=22, command=lambda: _move_row(
                seg_rows.index(r), 1), **button_style("secondary"))
            tip(up_b, "Move this segment up: the table, plots and exports follow its order.")
            tip(dn_b, "Move this segment down: the table, plots and exports follow its order.")
            sw = ctk.CTkLabel(f, text="■", font=FONT_LABEL, width=16, cursor="hand2")
            sw.pack(side="left")
            sw.bind("<Button-1>", lambda e: _color_menu(r, e))
            tip(sw, "Click to choose this segment's colour (table, plots, figures).")
            r.update(up=up_b, down=dn_b, swatch=sw)
            lbl_e = ctk.CTkEntry(f, width=130, placeholder_text="Label", **input_style())
            lbl_e.insert(0, label)
            lbl_e.pack(side="left", padx=(SPACE_XS, SPACE_M))
            ctk.CTkLabel(f, text="From (s):", font=FONT_SMALL, text_color=MUTED).pack(side="left")
            lo_e = ctk.CTkEntry(f, width=80, **input_style())
            lo_e.insert(0, _fmt_s(lo) if isinstance(lo, (int, float)) else str(lo))
            lo_e.pack(side="left", padx=(4, SPACE_M))
            ctk.CTkLabel(f, text="To (s):", font=FONT_SMALL, text_color=MUTED).pack(side="left")
            hi_e = ctk.CTkEntry(f, width=80, **input_style())
            hi_e.insert(0, _fmt_s(hi) if isinstance(hi, (int, float)) else str(hi))
            hi_e.pack(side="left", padx=(4, SPACE_S))
            len_l = ctk.CTkLabel(f, text="", font=FONT_SMALL, text_color=MUTED, width=70, anchor="w")
            len_l.pack(side="left")
            r.update(lbl=lbl_e, lo=lo_e, hi=hi_e, len=len_l)
            x_btn = ctk.CTkButton(f, text="✕", width=28, command=lambda: _remove_row(r),
                                  **button_style("secondary"))
            x_btn.pack(side="left", padx=(0, 2))
            up_b.pack(side="left", padx=(0, 2))
            dn_b.pack(side="left", padx=(0, SPACE_M))
            # The quality notes wrap in the room left on the row (one long
            # line used to run off the right edge of the window).
            qc_l = ctk.CTkLabel(f, text="", font=FONT_SMALL, text_color=MUTED, anchor="w",
                                justify="left", wraplength=480)
            qc_l.pack(side="left", fill="x", expand=True)
            _wrap = {"w": 480}

            def _rewrap(_e, w=qc_l) -> None:
                # The label's own width, never the event's: CTkLabel.bind also
                # sends the events of the text inside it, whose width follows
                # the wrap set here. Each then undid the other, without end:
                # the window froze.
                want = max(200, w.winfo_width() - 8)
                if abs(want - _wrap["w"]) > 4:
                    _wrap["w"] = want
                    w.configure(wraplength=want)
            qc_l.bind("<Configure>", _rewrap)
            r["qc"] = qc_l

            def _upd_len(_e=None) -> None:
                try:
                    d = float(hi_e.get()) - float(lo_e.get())
                    len_l.configure(text=f"= {_fmt_s(d)} s" if d > 0 else "⚠ end ≤ start",
                                    text_color=MUTED if d > 0 else RED)
                except ValueError:
                    len_l.configure(text="")
            for e in (lo_e, hi_e):
                e.bind("<KeyRelease>", _upd_len)
            _upd_len()
            seg_rows.append(r)

        add_bar = ctk.CTkFrame(seg_card, fg_color="transparent")
        add_bar.pack(fill="x", pady=(SPACE_XS, 0))

        def _add_segment() -> None:
            if len(seg_rows) >= MAX_SEGMENTS:
                return
            try:
                last_hi = float(seg_rows[-1]["hi"].get()) if seg_rows else 0.0
                last_d = float(seg_rows[-1]["hi"].get()) - float(seg_rows[-1]["lo"].get())
            except ValueError:
                last_hi, last_d = 0.0, 300.0
            lo = min(max(last_hi, 0.0), dur)
            name = f"Segment {chr(65 + len(seg_rows))}"
            if dur - lo < 1.0:
                # No room after the last segment (the default two fill the
                # recording): empty times to type, not an invalid segment.
                _add_row(name, "", "")
            else:
                _add_row(name, lo, min(lo + max(last_d, 1.0), dur))
            _refresh_add_btn()
            _refresh_rows()

        add_btn = ctk.CTkButton(add_bar, text="＋  Add segment", width=0, command=_add_segment,
                                **button_style("secondary"))
        add_btn.pack(side="left")
        ctk.CTkLabel(add_bar, text=f"up to {MAX_SEGMENTS}",
                     font=FONT_MICRO, text_color=MUTED).pack(side="left", padx=(SPACE_M, 0))

        def _refresh_add_btn() -> None:
            add_btn.configure(state="normal" if len(seg_rows) < MAX_SEGMENTS else "disabled")

        _set_rows([("Segment A", 0.0, float(int(dur / 2))),
                   ("Segment B", float(int(dur / 2)), float(int(dur)))])

        # ── Run / export bar ──────────────────────────────────────────────
        ctk.CTkFrame(seg_card, height=1, fg_color=BORDER).pack(fill="x", pady=SPACE_M)
        ctrl = ctk.CTkFrame(seg_card, fg_color="transparent")
        ctrl.pack(fill="x")
        lbl_status = ctk.CTkLabel(seg_card, text="", font=FONT_SMALL, text_color=MUTED,
                                  anchor="w", justify="left")
        lbl_status.pack(fill="x", pady=(SPACE_S, 0))
        # A slot of fixed size always in the row: the bar shows and hides in
        # it without moving the controls.
        progress_slot = ctk.CTkFrame(ctrl, fg_color="transparent", width=200, height=8)
        progress_slot.pack(side="right", padx=(SPACE_M, 0))
        progress_slot.pack_propagate(False)
        progress_bar = ctk.CTkProgressBar(progress_slot, height=8, mode="indeterminate",
                                          progress_color=TEAL)
        run_btn = ctk.CTkButton(ctrl, text="▶  Compare", **button_style("primary"))
        run_btn.pack(side="left")
        # Length of the non-overlapping blocks each segment is summarised by
        # (compare_segment_blocks): no beat-level test, see analysis.
        ctk.CTkLabel(ctrl, text="Block (s):", font=FONT_SMALL,
                     text_color=MUTED).pack(side="left", padx=(SPACE_L, 4))
        ent_block = ctk.CTkEntry(ctrl, width=55, **input_style())
        ent_block.insert(0, f"{MouseECG.SEGMENT_BLOCK_S:g}")
        ent_block.pack(side="left")

        # ── Results: block summary, table, then the plot across the page ──
        res_hdr, res = _section("Results")
        lbl_mw = ctk.CTkLabel(res, text="Set the segments above, then click ▶ Compare.",
                              font=FONT_SMALL, text_color=MUTED, anchor="w", justify="left")
        lbl_mw.pack(fill="x", pady=(0, SPACE_S))

        # One text widget with tab stops, like the Rhythm & HRV metric table:
        # the values line up under their segment, a row per metric.
        _scale = THEME.font_scale
        _fsize = -int(round(12 * _scale))
        tbl = tk.Text(res, bg=CARD, fg=TEXT, bd=0, highlightthickness=0, wrap="none",
                      font=(THEME.font_family, _fsize), height=2, cursor="arrow",
                      padx=SPACE_S, spacing1=2, spacing3=2)
        tbl.tag_configure("head", font=(THEME.font_family, _fsize, "bold"), foreground=MUTED)
        tbl.tag_configure("stripe", background=BG)
        tbl.tag_configure("unit", foreground=MUTED)
        # A metric family's header, as in the Rhythm & HRV table.
        tbl.tag_configure("family", font=(THEME.font_family, _fsize, "bold"), foreground=BLUE,
                          spacing1=SPACE_S)
        tbl.tag_configure("delta", foreground=MUTED,
                          font=(THEME.font_family, -int(round(11 * _scale))))
        # The main measure, above the table: the change of heart rate.
        tbl.tag_configure("headline", font=(THEME.font_family, -int(round(14 * _scale)), "bold"),
                          foreground=TEXT, spacing3=SPACE_XS)
        tbl.tag_configure("headline_note", foreground=MUTED,
                          font=(THEME.font_family, -int(round(11 * _scale))))
        tbl.configure(state="disabled")

        # What the Δ % are against: shown from the first run with two
        # segments or more. A segment (all against it) or the previous one
        # (pairwise: S2 vs S1, S3 vs S2...); any pair A vs B is A as the
        # reference. Changing it re-renders without recomputing the stats.
        ref_bar = ctk.CTkFrame(res, fg_color="transparent")
        ctk.CTkLabel(ref_bar, text="Δ % against:", font=FONT_SMALL,
                     text_color=MUTED).pack(side="left")
        _ref_opts: "dict[str, Any]" = {}
        cb_ref = ctk.CTkComboBox(ref_bar, width=240, values=[""], state="readonly",
                                 **combo_style())
        cb_ref.pack(side="left", padx=(4, SPACE_M))
        lbl_ref = ctk.CTkLabel(ref_bar, text="", font=FONT_SMALL, text_color=MUTED,
                               anchor="w")
        lbl_ref.pack(side="left", fill="x", expand=True)
        tip(cb_ref, "The segment every other one is compared with (its Δ % column and the "
                    "block-mean line above), or each with the one before it. For one pair "
                    "A vs B, choose A. The exports and the quality checks follow.")
        grid = ctk.CTkFrame(res, fg_color="transparent")
        grid.pack(fill="x")
        # Under the table and plot, small: the descriptive block statistics
        # (a p per comparison) and why they are only descriptive -- the
        # numbers themselves are in the table (HR, mean / SD of block means).
        lbl_blocks = ctk.CTkLabel(res, text="", font=FONT_MICRO, text_color=MUTED,
                                  anchor="w", justify="left")
        res.bind("<Configure>", lambda e: (
            lbl_mw.configure(wraplength=max(200, e.width - 8)),
            lbl_blocks.configure(wraplength=max(200, e.width - 8))))
        grid.grid_columnconfigure(1, weight=1)
        tbl.lift(grid)
        plot_box = ctk.CTkFrame(grid, fg_color="transparent")

        def _place(n_segs: int) -> None:
            """Table and plot side by side, the plot under the table when the
            table needs the width (more than 3 segments)."""
            tbl.grid_forget(); plot_box.grid_forget()
            tbl.grid(in_=grid, row=0, column=0, sticky="nw")
            if n_segs <= 3:
                plot_box.grid(row=0, column=1, sticky="nsew", padx=(CARD_PAD, 0))
            else:
                plot_box.grid(row=1, column=0, columnspan=2, sticky="ew", pady=(SPACE_M, 0))
        view_bar = ctk.CTkFrame(plot_box, fg_color="transparent")
        view_bar.pack(fill="x", pady=(0, SPACE_S))
        # ncols: the Poincaré columns last drawn (None: no Poincaré drawn).
        _view: "dict[str, Any]" = {"mode": "rr", "ncols": None}
        # The same pills as the other tabs' views (Time course, Breathing).
        _view_modes = {"RR tachograms": "rr", "HR tachograms": "hr",
                       "Breathing": "br", "Poincaré": "poincare"}

        def _set_view(label: str) -> None:
            """*label* a pill's text, or a mode ("rr", "poincare"...: a session)."""
            mode = _view_modes.get(label, label)
            if mode not in _view_modes.values():
                return
            _view["mode"] = mode
            name = next(k for k, v in _view_modes.items() if v == mode)
            if view_pills.get() != name:
                view_pills.set(name)
            if _state["segs"] is not None:
                _redraw_plot()

        view_pills = PillGroup(view_bar, list(_view_modes), command=_set_view, compact=True)
        view_pills.set("RR tachograms")
        view_pills.pack(side="left", padx=(0, SPACE_S))
        # Display only: SD1, SD2 and the ellipse use the measured values.
        if not hasattr(self, "_compare_jitter"):
            self._compare_jitter = True                   # kept across tab rebuilds
        chk_jitter = ctk.CTkCheckBox(view_bar, text="Jitter Poincaré points", font=FONT_SMALL,
                                     text_color=MUTED, fg_color=BLUE, checkmark_color="white",
                                     border_color=BORDER2, width=16)
        if self._compare_jitter:
            chk_jitter.select()

        def _on_jitter() -> None:
            self._compare_jitter = bool(chk_jitter.get())
            if _state["segs"] is not None and _view["mode"] == "poincare":
                _redraw_plot()
        chk_jitter.configure(command=_on_jitter)
        chk_jitter.pack(side="left", padx=(SPACE_M, 0))
        tip(chk_jitter, "On: points on the sampling grid (1 ms at 1 kHz) are spread by "
                        "± half a step so the cloud's density shows. Off: every point at its "
                        "measured value. Display and figure export only; SD1, SD2 and the "
                        "ellipse never change.")
        plot_card = ctk.CTkFrame(plot_box, fg_color=CARD, corner_radius=0,
                                 height=_PLOT_CARD_H)
        plot_card.pack(fill="x")
        plot_card.pack_propagate(False)        # a scrolling page gives no height to fit
        plot_slot = CanvasSlot(plot_card, 14, 4.6, toolbar=False, yscale_bar=True,
                               placeholder="Click ▶ Compare to overlay tachograms",
                               collapse_empty=True)
        plot_slot.enable_wheel_yzoom()

        def _poincare_grid(n: int) -> "tuple[int, int]":
            """(columns, rows) of the Poincaré panels. Every panel keeps the
            size it has on a single row (one row height, _POINCARE_ROW_H): as
            many columns as the card's width holds at that size (at most 4),
            and further segments wrap onto new rows, which grow the card,
            instead of every panel shrinking as segments are added."""
            scale = plot_card._get_widget_scaling()
            width = plot_card.winfo_width() / scale     # CTk units, like heights
            fit = int(width // _POINCARE_COL_W) if width > 1 else 4
            ncols = max(1, min(n, 4, fit))
            return ncols, -(-n // ncols)

        def _cur_comps(segs: "list[dict]") -> "list[Optional[int]]":
            """The comparators shown: those of the kept result for *segs*,
            else the selector's."""
            res_ = self.analysis.last_comparison
            if res_ is not None and res_.segs is segs:
                return res_.comps
            return reference_comparators(len(segs), _state["ref"])

        def _fit_plot_card(_event: "Any" = None) -> None:
            """The card's height for the view shown: one row for the
            tachograms (one fixed-size row per pair in Pairs mode), one
            fixed-size row per row of Poincaré panels. On a resize (an
            event) that changes how many Poincaré columns the card holds --
            also when a freshly built card reaches its real width after a
            draw (session restore, UI rebuild) -- the panels are redrawn."""
            segs = _state["segs"]
            if (_event is not None and _view["mode"] == "poincare" and segs
                    and _view["ncols"] is not None
                    and _poincare_grid(len(segs))[0] != _view["ncols"]):
                _redraw_plot()
                return
            if _view["mode"] == "poincare" and segs:
                rows = _poincare_grid(len(segs))[1]
                # + the gap the layout puts between two rows of panels.
                height = (_YBAR_H + rows * _POINCARE_ROW_H
                          + (rows - 1) * _POINCARE_ROW_GAP)
            elif segs:
                panels = len(tachogram_groups(len(segs), _cur_comps(segs)))
                height = max(_PLOT_CARD_H, _YBAR_H + panels * _TACHO_ROW_H)
            else:
                height = _PLOT_CARD_H
            if int(plot_card.cget("height")) != height:
                plot_card.configure(height=height)
        # A narrower window holds fewer columns, so more rows: refit on resize.
        plot_card.bind("<Configure>", _fit_plot_card, add="+")
        _place(2)

        _METRICS: "list[tuple[str, str, str]]" = list(self._SEGMENT_TABLE_METRICS)

        def _metrics_now(segs: "list[dict]") -> "list[tuple[str, str, str]]":
            """The table's metrics: the Breathing rows too once the segments
            carry them (breaths found on the Breathing tab)."""
            from ecg.experimental.breath_hr import COUPLING_METRICS
            from ecg.experimental.respiration import BREATH_METRICS
            out = list(_METRICS)
            out += segment_interval_metrics(segs)
            if any("br_n" in s_ for s_ in segs):
                out += list(BREATH_METRICS) + list(COUPLING_METRICS)
            return out

        def _add_breathing(segs: "list[dict]") -> bool:
            """Each segment's breathing metrics, from the breaths of the
            Breathing tab when they were found on the current peaks; True
            when added (any former ones are removed otherwise)."""
            from ecg.experimental.breath_hr import COUPLING_METRICS, coupling, coupling_metrics
            from ecg.experimental.respiration import BREATH_METRICS, breath_metrics
            from ecg.experimental.respiration import rate_series as resp_rate_series
            from ecg.experimental.respiration import exclusions as resp_exclusions
            br = getattr(self.analysis, "breathing", None)
            det = getattr(self, "detection", None)
            rp_now = getattr(det, "rpeaks_ok", None)
            from ecg.experimental.respiration import peaks_basis
            from ecg.io.breathing_export import rr_options
            ok = (br is not None
                  and getattr(self.analysis, "breathing_basis", None) == peaks_basis(rp_now))
            if ok:
                from ecg.ui.tab_breathing import rate_trend
                review_all = resp_exclusions(self.analysis)
                rr_opts = rr_options(self)
                t_all, each_all = resp_rate_series(br, review_all)
                _t2, trend_all = rate_trend(br, review=review_all)
            for s_ in segs:
                for key in [*(k for k, _n, _u in [*BREATH_METRICS, *COUPLING_METRICS]),
                            *BR_TRACE_KEYS]:
                    s_.pop(key, None)
                if ok:
                    # the rate of the breaths inside the segment (Breathing view)
                    m_ = ((t_all >= float(s_.get("t_lo", 0.0)))
                          & (t_all < float(s_.get("t_hi", 0.0))))
                    s_["t_br"], s_["br_each"] = t_all[m_], each_all[m_]
                    s_["br_trend"] = trend_all[m_]
                    # without the breaths in noise (Breathing tab)
                    review = resp_exclusions(self.analysis)
                    lo_, hi_ = float(s_.get("t_lo", 0.0)), float(s_.get("t_hi", 0.0))
                    s_.update(breath_metrics(br, lo_, hi_, review=review))
                    # the heart with the breathing: RSA, the lag
                    fs_ = getattr(getattr(self, "signal", None), "fs", None)
                    if fs_:
                        try:
                            s_.update(coupling_metrics(coupling(br, rp_now, float(fs_),
                                                                review, lo_, hi_, **rr_opts)))
                        except Exception as exc:     # the other rows stay
                            log.debug("compare: breathing coupling: %s", exc)
            return ok

        def _refresh_breathing_rows() -> None:
            """New breaths (Breathing tab): the table of the last run gains or
            updates its Breathing rows."""
            if not tbl.winfo_exists() or not _state.get("segs"):
                return
            _add_breathing(_state["segs"])
            res_ = self.analysis.last_comparison
            if res_ is not None:
                res_.metrics = _metrics_now(_state["segs"])
            _render_comparison()
            if _view["mode"] == "br":
                _redraw_plot()
        self._refresh_compare_breathing = _refresh_breathing_rows

        def _fmt(v: "Any") -> str:
            try:
                fv = float(v)
                if not np.isfinite(fv):
                    return "—"
                if abs(fv) >= 100: return f"{fv:.1f}"
                if abs(fv) >= 10:  return f"{fv:.2f}"
                return f"{fv:.3f}"
            except Exception:
                return str(v) if v else "—"

        def _delta(va: float, vb: float) -> float:
            return (100.0 * (vb - va) / abs(va)
                    if np.isfinite(va) and np.isfinite(vb) and abs(va) > 1e-9 else float("nan"))

        _COUNT_KEYS = {"n_beats", "n_blocks", "duration_s", "br_n", "br_excluded"}

        def _fmt_cell(key: str, v: float) -> str:
            if key in _COUNT_KEYS and np.isfinite(v) and float(v).is_integer():
                return f"{v:.0f}"
            return _fmt(v)

        def _seg_names(segs: "list[dict]") -> "list[str]":
            """What the screen calls the segments: their labels, unless two
            are the same (or one is empty / reserved) -- then the export tags
            (unique_tags: A, B, C...), followed by the label, so the selector,
            the table, the caption and the exports name the same segment."""
            labels = [str(s_.get("label") or "").strip() for s_ in segs]
            tags = unique_tags(labels)
            if tags == labels:
                return labels
            return [f"{t}: {lbl}" if lbl else t for t, lbl in zip(tags, labels)]

        def _populate_table(segs: "list[dict]", comps: "list[Optional[int]]") -> None:
            """The metric table: each segment's values, then the Δ % against
            its comparator (comps[k]; none for the reference, marked ref.)."""
            import tkinter.font as tkfont
            head_font = tkfont.Font(font=(THEME.font_family, _fsize, "bold"))
            gap = int(14 * _scale)
            pairwise = not isinstance(comparators_reference(comps), int)
            n = len(segs)
            names = _seg_names(segs)

            def _seg_head(k: int) -> str:
                # Pairwise has no single reference: the first segment is only
                # the start of the chain, not marked.
                return names[k] + (" (ref.)" if comps[k] is None and n > 1
                                   and not pairwise else "")

            def _d_head(k: int) -> str:
                # One reference: the caption says which, "Δ %" is enough;
                # pairwise every column names its own comparator.
                j = comps[k]
                if not pairwise or j is None:
                    return "Δ %"
                # Whole label up to 18 characters ("Pre Stim 10min" fits), so
                # the pairs of a Pre / Post protocol read without guessing.
                lbl = names[j] if len(names[j]) <= 18 else names[j][:17] + "…"
                return f"Δ % vs {lbl}"
            x = int(270 * _scale)
            stops = []
            for k in range(n):
                # Wide enough for its header (a long label no longer runs
                # into the column on its left).
                x += max(int(110 * _scale), head_font.measure(_seg_head(k)) + gap)
                stops += [x, "right"]
                if comps[k] is not None:
                    x += max(int(80 * _scale), head_font.measure(_d_head(k)) + gap)
                    stops += [x, "right"]
            # Text width is in characters: from the font's own "0".
            char_px = max(1, tkfont.Font(font=tbl.cget("font")).measure("0"))
            tbl.configure(state="normal", tabs=stops, width=int(x / char_px) + 3)
            _place(len(segs))
            tbl.delete("1.0", "end")
            seg_cols = _seg_colors()
            for k, s_ in enumerate(segs):
                tbl.tag_configure(f"seg{k}", font=(THEME.font_family, _fsize, "bold"),
                                  foreground=seg_cols[k])
            # The main measure first: Δ HR of each comparison, in bpm and %.
            from ecg.core.analysis import delta_hr
            n_head = 0
            for k in range(n):
                j = comps[k]
                if j is None:
                    continue
                d_bpm, d_pct = delta_hr(segs[j], segs[k])
                if not np.isfinite(d_bpm):
                    continue
                tbl.insert("end", f"Δ HR  {names[k]} vs {names[j]}:  "
                                  f"{d_bpm:+.1f} bpm  ({d_pct:+.1f} %)", "headline")
                tbl.insert("end", "   mean HR 60000/mean NN  "
                                  f"{segs[j]['hr_mean']:.1f} → {segs[k]['hr_mean']:.1f} bpm\n",
                           "headline_note")
                n_head += 1
            tbl.insert("end", "Metric", "head")
            for k in range(n):
                tbl.insert("end", "\t")
                tbl.insert("end", _seg_head(k), f"seg{k}")
                if comps[k] is not None:
                    tbl.insert("end", "\t" + _d_head(k), "head")
            # One section per metric family (Heart rate, HRV time domain...),
            # each under its header, the metrics in their order inside.
            n_lines = 1 + n_head
            sections = by_family(_metrics_now(segs), lambda m: family_of(m[1]))
            for fam, items in sections:
                tbl.insert("end", "\n" + fam.upper(), "family")
                n_lines += 1 + len(items)
                for ri, (key, name, unit) in enumerate(items):
                    _metric_line(key, name, unit, ri, segs, comps)
            own_line_stripes(tbl)
            # The headers' space above (spacing1) is not counted in lines:
            # without it the last metric is cut off.
            line_px = tkfont.Font(font=tbl.cget("font")).metrics("linespace") + 4
            n_lines += -(-len(sections) * SPACE_S // max(1, line_px))
            tbl.configure(height=n_lines, state="disabled")

        def _metric_line(key: str, name: str, unit: str, ri: int, segs: "list[dict]",
                         comps: "list[Optional[int]]") -> None:
            """One metric row of the table: name, unit, each segment's value
            and its Δ % against its comparator."""
            line = ("stripe",) if ri % 2 == 0 else ()
            tbl.insert("end", "\n" + name, line)
            if unit:
                tbl.insert("end", f"  {unit}", ("unit",) + line)
            vals = [float(s_.get(key, float("nan"))) for s_ in segs]
            for k, v in enumerate(vals):
                tbl.insert("end", "\t" + _fmt_cell(key, v), line)
                j = comps[k]
                if j is None:
                    continue
                d = _delta(vals[j], v)
                if not np.isfinite(d):
                    txt = "—"
                elif abs(d) < 0.05:
                    txt = "0.0 %"
                else:
                    txt = f"{'▲' if d > 0 else '▼'} {abs(d):.1f} %"
                tbl.insert("end", "\t" + txt, ("delta",) + line)

        def _rr_drawer(segs: "list[dict]", colors: "list[str]",
                       comps: "Optional[list[Optional[int]]]" = None, quantity: str = "rr"):
            """The RR (or HR) tachograms of *segs*, as a draw function: end to
            end, or one panel per pair when *comps* are Pairs (draw_rr_tachograms)."""
            names = _seg_names(segs)
            return lambda fig: draw_rr_tachograms(fig, segs, colors, comps, names, quantity)

        def _redraw_plot() -> None:
            segs = _state["segs"]
            colors = _seg_colors()
            _fit_plot_card()
            if _view["mode"] == "poincare":
                ncols = _poincare_grid(len(segs))[0]
                _view["ncols"] = ncols
                plot_slot.update(lambda fig: draw_poincare_set(
                    fig, segs, colors, jitter=self._compare_jitter, ncols=ncols))
            else:
                _view["ncols"] = None
                plot_slot.update(_rr_drawer(segs, colors, _cur_comps(segs), _view["mode"]))

        def _show_flags(flags: "list[list[str]]") -> None:
            for r, fl in zip(seg_rows, flags):
                r["qc"].configure(text=("⚠  " + "  ·  ".join(fl)) if fl else "✓  quality ok",
                                  text_color=ORANGE if fl else GREEN)

        def _pair_cmps(segs: "list[dict]", comps: "list[Optional[int]]") -> "list[dict]":
            """compare_segments of every (comparator, segment) pair, in the
            order of ComparisonResult.pairs. Cheap (block means only)."""
            from ecg.core.analysis import compare_segments
            return [compare_segments(segs[j], segs[k]) for j, k in comparison_pairs(comps)]

        def _fill_ref_choices(segs: "list[dict]") -> None:
            """The selector's choices for *segs*: each segment, pairwise from
            three on (with two it is the first as the reference), and pairs
            (2 vs 1, 4 vs 3...) from four on (with three it is one pair and a
            segment alone)."""
            _ref_opts.clear()
            # Unique names: two segments with the same label stay two choices.
            for k, name in enumerate(_seg_names(segs)):
                _ref_opts[f"{name} (reference)"] = k
            if len(segs) > 2:
                _ref_opts["Previous segment (pairwise)"] = PAIRWISE
            if len(segs) > 3:
                _ref_opts["Pairs (2 vs 1, 4 vs 3, 6 vs 5)"] = PAIRS
            if _state["ref"] not in _ref_opts.values():
                _state["ref"] = 0
            cb_ref.configure(values=list(_ref_opts))
            cb_ref.set(next((name for name, v in _ref_opts.items() if v == _state["ref"]),
                            next(iter(_ref_opts), "")))
            if len(segs) > 1:
                if not ref_bar.winfo_manager():
                    ref_bar.pack(fill="x", pady=(0, SPACE_S), before=grid)
            elif ref_bar.winfo_manager():
                ref_bar.pack_forget()

        def _render_comparison() -> None:
            """The comparison text, quality flags and table of the last run,
            and what the app keeps of it, for the reference in _state."""
            segs, cmps, flags = _state["segs"], _state["cmps"], _state["flags"]
            res_ = self.analysis.last_comparison
            comps = res_.comps if res_ is not None else reference_comparators(len(segs))
            pairs = comparison_pairs(comps)
            names = _seg_names(segs)
            # A vs B of the old two-segment API: the first compared pair.
            self._last_seg_a = segs[pairs[0][0]] if pairs else segs[0]
            self._last_seg_b = segs[pairs[0][1]] if pairs else None
            # The run's placeholder gone; the block statistics under the
            # results, one short entry per comparison.
            if lbl_mw.winfo_manager():
                lbl_mw.pack_forget()
            lbl_blocks.configure(text=block_stats_text(cmps, pairs, names))
            if cmps and not lbl_blocks.winfo_manager():
                lbl_blocks.pack(fill="x", pady=(SPACE_S, 0), after=grid)
            elif not cmps and lbl_blocks.winfo_manager():
                lbl_blocks.pack_forget()
            # The selector names a single reference itself (its column is
            # marked ref.); pairwise and pairs say what is against what.
            single_ref = isinstance(comparators_reference(comps), int)
            lbl_ref.configure(text=comparators_caption(comps, names)
                              if len(segs) > 1 and not single_ref else "")
            _show_flags(flags)
            _populate_table(segs, comps)

        def _on_ref_pick(choice: str) -> None:
            """A new reference after a run: the block comparisons, flags and
            table follow it; the segment statistics are not recomputed."""
            if choice not in _ref_opts:
                return
            _state["ref"] = _ref_opts[choice]
            segs = _state["segs"]
            res_ = self.analysis.last_comparison
            if not segs or res_ is None or res_.segs is not segs:
                return
            comps = reference_comparators(len(segs), _state["ref"])
            cmps = _pair_cmps(segs, comps)
            flags = quality_flags(segs, None, comparators=comps)
            _state.update(cmps=cmps, flags=flags)
            res_.comparators, res_.cmps, res_.flags = list(comps), cmps, flags
            _render_comparison()
            # Pairs draws one tachogram panel per pair, the other modes one.
            if _view["mode"] in ("rr", "hr", "br"):
                _redraw_plot()

        cb_ref.configure(command=_on_ref_pick)

        def _reorder_shown(order: "list[int]") -> None:
            """The comparison shown in the order *order* (old indices, new
            order): segments, colours and windows move, a reference segment
            stays the reference; the block comparisons and flags follow it,
            the segment statistics are not recomputed."""
            segs = _state["segs"]
            if not segs or sorted(order) != list(range(len(segs))):
                return
            new_segs = [segs[i] for i in order]
            ref = _state["ref"]
            if isinstance(ref, int) and not isinstance(ref, bool) and 0 <= ref < len(segs):
                _state["ref"] = order.index(ref)
            comps = reference_comparators(len(new_segs), _state["ref"])
            cmps = _pair_cmps(new_segs, comps)
            flags = quality_flags(new_segs, None, comparators=comps)
            cols = _state["colors"] or segment_color_slots([None] * len(segs))
            run = _state["run"]
            if run is not None and len(run["rows"]) == len(segs):
                run = {**run, "rows": [list(run["rows"][i]) for i in order]}
            _state.update(segs=new_segs, cmps=cmps, flags=flags, run=run,
                          colors=[cols[i] for i in order])
            res_ = self.analysis.last_comparison
            if res_ is not None and res_.segs is segs:
                res_.segs, res_.cmps, res_.flags = new_segs, cmps, flags
                res_.comparators = list(comps)
                res_.colors = list(_state["colors"])
                self.analysis.last_comparison_run = run
            _fill_ref_choices(new_segs)
            _render_comparison()
            _redraw_plot()
            _refresh_group_card(self)

        def _measure_intervals_first() -> bool:
            """Start the interval delineation (Morphology & Intervals) when
            the recording's intervals are not measured, with the comparison
            to follow; True when started."""
            results = getattr(self.analysis, "results", None)
            if results is None:
                return False
            ivl = results.get("intervals")
            if ivl is not None and "QRS_ms" in getattr(ivl, "columns", ()):
                return False
            sig_now = self._compare_signature()
            if _state.get("ivl_auto_for") == sig_now:
                return False
            _state["ivl_auto_for"] = sig_now

            def _then() -> None:
                if run_btn.winfo_exists():
                    _run_compare()

            if not self.analysis_ctrl.run_intervals(then=_then):
                # Refused (another job running, not ready): a later click tries again.
                _state["ivl_auto_for"] = None
                return False
            lbl_status.configure(text="  Measuring the intervals (PR, QRS, amplitudes)…",
                                 text_color=ORANGE)
            return True

        def _run_compare(run: "Optional[dict]" = None) -> None:
            """Compare the rows typed, or the windows and block length of
            *run* (a restored setup's, the rows shown being those typed)."""
            if run is not None:
                windows = [(str(lbl), float(lo), float(hi)) for lbl, lo, hi in run["rows"]]
                block_s = float(run["block_s"])
            else:
                try:
                    windows = _read_rows()
                except ValueError as exc:
                    lbl_status.configure(text=f"⚠  {exc}", text_color=RED); return
                try:
                    block_s = float(ent_block.get())
                    if not (np.isfinite(block_s) and block_s > 0):
                        raise ValueError("block length")
                except ValueError:
                    lbl_status.configure(
                        text="⚠  Block length must be a positive number of seconds",
                        text_color=RED)
                    return
            for i, (_lbl, lo, hi) in enumerate(windows):
                if lo >= hi:
                    lbl_status.configure(text=f"⚠  Segment {i + 1}: start ≥ end", text_color=RED)
                    return
                if lo < 0 or hi > dur:
                    lbl_status.configure(
                        text=f"⚠  Segment {i + 1}: outside recording ({dur:.1f} s)",
                        text_color=RED)
                    return
            nonlocal vlf, lf, hf
            vlf, lf, hf = self._get_freq_bands()    # chosen on Rhythm & HRV, maybe since
            lbl_bands.configure(text=_bands_text())
            # A click on Compare measures the intervals first when they are
            # not yet (PR, QRS and the wave amplitudes of each segment),
            # then compares; once per recording, so a failed or refused
            # delineation does not block the comparison.
            if run is None and _measure_intervals_first():
                return
            # The windows being computed: a Save Session or a UI rebuild
            # before the result lands keeps (and re-runs) this comparison.
            _state["inflight"] = {"rows": [[str(l), float(lo), float(hi)]
                                           for l, lo, hi in windows],
                                  "block_s": float(block_s)}
            run_btn.configure(state="disabled")
            _refresh_rows()
            progress_bar.place(relx=0, rely=0, relwidth=1, relheight=1)
            progress_bar.start()
            lbl_status.configure(text="  Computing…", text_color=ORANGE)
            # HRV inputs read on the main thread: the user's RR bounds and
            # the beats removed by artifact correction (excluded spans).
            rr_lo, rr_hi = self.analysis_ctrl.hrv_rr_bounds()
            seg_breaks   = self.analysis_ctrl.hrv_breaks(rp)
            seg_ivl      = (getattr(self.analysis, "results", None) or {}).get("intervals")
            _state["ivl"] = seg_ivl     # what the run read (_current_comparison)
            import threading as _th

            def _worker():
                try:
                    from ecg.core.analysis import compute_segment_stats
                    seg_kw = dict(lf_band=lf, hf_band=hf, vlf_band=vlf,
                                  rr_min_ms=rr_lo, rr_max_ms=rr_hi,
                                  breaks=seg_breaks, block_s=block_s,
                                  intervals=seg_ivl)
                    segs = [compute_segment_stats(sig, rp, fs, lo, hi, lbl, **seg_kw)
                            for lbl, lo, hi in windows]
                except Exception as exc:
                    log.exception("Segment comparison worker failed")
                    win.after(0, lambda e=exc: _on_worker_error(e))
                    return
                win.after(0, lambda: _on_done(segs, windows, block_s))

            _th.Thread(target=_worker, daemon=True).start()

        def _on_worker_error(exc: Exception) -> None:
            if not run_btn.winfo_exists():      # the tab was rebuilt meanwhile
                return
            _state["inflight"] = None
            run_btn.configure(state="normal")
            _refresh_rows()
            progress_bar.stop(); progress_bar.place_forget()
            lbl_status.configure(text=f"⚠  Comparison failed — {exc}", text_color=RED)

        def _on_done(segs: "list[dict]", windows: "list[tuple[str, float, float]]",
                     block_s: float) -> None:
            if not run_btn.winfo_exists():      # the tab was rebuilt meanwhile
                return
            _state["inflight"] = None
            run_btn.configure(state="normal")
            _refresh_rows()
            progress_bar.stop(); progress_bar.place_forget()
            # An export's or an add's message is about the previous result.
            lbl_exp.configure(text="")
            lbl_exp.pack_forget()
            # The reference as it is NOW (the selector stays usable while
            # the worker runs), kept when it still exists for these
            # segments; then the cheap block-mean comparison of each
            # segment with its comparator (descriptive, no beat-level
            # test: beats are not replicates) and the quality flags.
            _fill_ref_choices(segs)
            comps = reference_comparators(len(segs), _state["ref"])
            try:
                cmps = _pair_cmps(segs, comps)
                flags = quality_flags(segs, None, comparators=comps)
            except Exception as exc:
                log.exception("Segment comparison failed")
                _on_worker_error(exc)
                return
            run_spec = {"rows": [[str(lbl), float(lo), float(hi)] for lbl, lo, hi in windows],
                        "block_s": float(block_s)}
            _add_breathing(segs)
            # The colours of the rows when they are the segments computed.
            specs = ([r["color"] for r in seg_rows] if len(seg_rows) == len(segs)
                     else [None] * len(segs))
            colors = segment_color_slots(specs)
            _state.update(segs=segs, cmps=cmps, flags=flags, run=run_spec, colors=colors)
            # Kept for the exports here and the main ones (Report tab),
            # with the recording state it rests on (_current_comparison).
            self.analysis.last_comparison = ComparisonResult(
                segs=segs, metrics=_metrics_now(segs), cmps=cmps, flags=flags,
                template="", subject=_subject(),
                filepath=self.signal.filepath or "", event=None,
                artefact_margin_s=None, block_s=block_s,
                lf_band=tuple(lf), hf_band=tuple(hf), comparators=list(comps),
                colors=list(colors))
            # The state the tab -- hence rp / sig of this run -- was
            # built for, not the app's now (peaks may have been edited
            # on another tab while the worker ran).
            self.analysis.last_comparison_basis = built_for
            self.analysis.last_comparison_intervals = _state.get("ivl")
            self.analysis.last_comparison_run = run_spec
            for b, kind in _export_btns:
                self._set_btn_enabled(b, True, kind)
            errs = [s["error"] for s in segs if s.get("error")]
            n_flag = sum(1 for f in flags if f)
            if errs:
                lbl_status.configure(text=f"⚠  {errs[0]}", text_color=RED)
            else:
                withheld = [s["label"] for s in segs if s.get("freq_withheld_reason")]
                short = [s["label"] for s in segs if np.isfinite(s.get("lf_hf", np.nan))
                         and short_window_text(None, lf, s.get("duration_s"))]
                low = [s["label"] for s in segs
                       if rmssd_limit_text(None, s.get("rmssd"), s.get("fs_hz"))]
                lbl_status.configure(
                    text="✓  " + "  ·  ".join(f"{s['label']}: {s['n_beats']} beats" for s in segs)
                         + (f"  ·  LF/HF withheld for {', '.join(withheld)}" if withheld else "")
                         + (f"  ·  ⚠ LF/HF uncertain for {', '.join(short)} "
                            f"(under {lf_min_duration_s(lf):.0f} s)" if short else "")
                         + (f"  ·  ⚠ RMSSD limited by the sampling rate for {', '.join(low)}"
                            if low else "")
                         + (f"  ·  ⚠ {n_flag} segment(s) to check" if n_flag else ""),
                    text_color=ORANGE if (withheld or short or low or n_flag) else GREEN)
            _render_comparison()
            _redraw_plot()

        # ── Export: Excel / CSV, Prism, clipboard, figures, group table ───
        def _result() -> "Optional[ComparisonResult]":
            res_ = self.analysis.last_comparison
            if res_ is None or not _state["segs"]:
                messagebox.showwarning("No results", "Run the comparison first.", parent=win)
                return None
            res_.subject = _subject()       # a subject typed after the run counts
            return res_

        def _stamp() -> str:
            return datetime.now().strftime("%Y-%m-%d %H:%M")

        def _base_name() -> str:
            return f"{_subject() or 'subject'}_segments_{datetime.now().strftime('%Y%m%d_%H%M%S')}"

        def _done(text: str, ok: bool = True, warn: bool = False) -> None:
            if not lbl_exp.winfo_manager():      # shown from the first export on
                lbl_exp.pack(fill="x", pady=(0, SPACE_XS), after=res_hdr)
            lbl_exp.configure(text=("✓  " if ok and not warn else "⚠  ") + text,
                              text_color=RED if not ok else ORANGE if warn else GREEN)

        def _export_excel() -> None:
            res_ = _result()
            if res_ is None:
                return
            path = filedialog.asksaveasfilename(
                parent=win, title="Export the segment comparison",
                defaultextension=".xlsx", initialfile=_base_name() + ".xlsx",
                filetypes=[("Excel workbook", "*.xlsx"), ("CSV (metric table)", "*.csv"),
                           ("All files", "*.*")])
            if not path:
                return
            try:
                if path.lower().endswith(".csv"):
                    write_csv(res_, path)
                else:
                    write_xlsx(res_, path, exported_at=_stamp())
            except Exception as exc:
                log.exception("comparison export")
                messagebox.showerror("Export", str(exc), parent=win)
                _done(f"export failed: {exc}", ok=False)
                return
            _done(f"saved → {os.path.basename(path)}")

        def _export_prism() -> None:
            prism_click(self, win, _prism_btn[0], _export_prism_new, _export_prism_template)

        def _export_prism_template(tpl: "Optional[str]" = None) -> None:
            res_ = _result()
            if res_ is None:
                return
            direct = bool(tpl)          # "One click": the last template, not chosen
            tpl = tpl or ask_prism_template(self, win)
            if not tpl:
                return
            out = ask_filled_path(win, tpl, _base_name())
            if not out:
                return
            try:
                report = fill_template(tpl, recording_tables(res_), out,
                                       notes=pzfx_notes(res_, _stamp())
                                       + [("Prism template", os.path.basename(tpl))])
            except Exception as exc:
                if not isinstance(exc, PrismTemplateError):
                    log.exception("comparison Prism template")
                messagebox.showerror("Prism template", str(exc), parent=win)
                _done(f"Prism template: {exc}", ok=False)
                return
            _done(f"Prism template {os.path.basename(tpl)}: {report.summary()} → "
                  f"{os.path.basename(out)}" + (f" ({PRISM_DIRECT_HINT})" if direct else ""),
                  warn=report.warn)

        def _export_prism_new() -> None:
            res_ = _result()
            if res_ is None:
                return
            path = filedialog.asksaveasfilename(
                parent=win, title="Export the segment comparison to GraphPad Prism",
                defaultextension=".pzfx", initialfile=_base_name() + ".pzfx",
                filetypes=[("GraphPad Prism", "*.pzfx"), ("All files", "*.*")])
            if not path:
                return
            try:
                n = write_pzfx(res_, path, exported_at=_stamp())
            except Exception as exc:
                log.exception("comparison Prism export")
                messagebox.showerror("Prism export", str(exc), parent=win)
                _done(f"Prism export failed: {exc}", ok=False)
                return
            _done(f"Prism: {n} tables → {os.path.basename(path)}")

        def _copy_table() -> None:
            res_ = _result()
            if res_ is None:
                return
            win.clipboard_clear()
            win.clipboard_append(comparison_tsv(res_))
            _done("metric table copied — paste it into Excel or Prism")

        def _export_figures() -> None:
            res_ = _result()
            if res_ is None:
                return
            path = filedialog.asksaveasfilename(
                parent=win, title="Save the comparison figures (RR / HR tachograms and Poincaré)",
                defaultextension=".png", initialfile=_base_name() + ".png",
                confirmoverwrite=False,
                filetypes=[("PNG image (300 dpi)", "*.png"), ("PDF (vector)", "*.pdf"),
                           ("SVG (vector)", "*.svg"), ("All files", "*.*")])
            if not path:
                return
            base, ext = os.path.splitext(path)
            ext = ext.lower() if ext.lower() in (".png", ".pdf", ".svg") else ".png"
            targets = [base + sfx + ext for sfx in ("_tachograms", "_poincare")]
            existing = [os.path.basename(t) for t in targets if os.path.exists(t)]
            if existing and not messagebox.askyesno(
                    "Figures", "Replace " + " and ".join(existing) + "?", parent=win):
                return
            segs_ = res_.segs
            colors = segment_colors(res_.colors or [None] * len(segs_))
            # The exported Poincaré figure has 2 panels a row (a Pre/Post
            # pair side by side), not the 4 of the on-screen view.
            p_cols = max(1, min(len(segs_), 2))
            n_rows = -(-len(segs_) // p_cols)
            n_tacho = len(tachogram_groups(len(segs_), res_.comps))
            written = []
            figs = [("_tachograms", (10, 4 if n_tacho == 1 else 3 * n_tacho),
                     _rr_drawer(segs_, colors, res_.comps)),
                    ("_hr_tachograms", (10, 4 if n_tacho == 1 else 3 * n_tacho),
                     _rr_drawer(segs_, colors, res_.comps, "hr"))]
            # the breathing rate, once the breaths are found (Breathing tab)
            if any(len(s_.get("t_br", ())) for s_ in segs_):
                figs.append(("_breathing", (10, 4 if n_tacho == 1 else 3 * n_tacho),
                             _rr_drawer(segs_, colors, res_.comps, "br")))
            figs.append(("_poincare", (4 * p_cols, 4.6 * n_rows),
                         lambda fig: draw_poincare_set(fig, segs_, colors, title=_subject(),
                                                       jitter=self._compare_jitter,
                                                       ncols=p_cols)))
            for suffix, figsize, draw in figs:
                out = base + suffix + ext
                try:
                    # On white with the publication style, whatever the theme.
                    with publication_style():
                        fig = Figure(figsize=figsize, dpi=300, facecolor="white",
                                     layout="constrained")
                        if draw(fig) is not False:
                            fig.savefig(out, dpi=300, facecolor="white", bbox_inches="tight")
                            written.append(os.path.basename(out))
                    plt.close(fig)
                except Exception as exc:
                    log.warning("comparison figure %s: %s", out, exc)
                    _done(f"figure {os.path.basename(out)} failed: {exc}", ok=False)
                    return
            _done("figures → " + "  +  ".join(written))

        def _add_to_group() -> None:
            res_ = _result()
            if res_ is None:
                return
            path = filedialog.asksaveasfilename(
                parent=win, title="Group table: add this recording (created if new)",
                defaultextension=".xlsx", initialfile="group_segments.xlsx",
                confirmoverwrite=False, filetypes=[("Excel workbook", "*.xlsx"), ("All files", "*.*")])
            if not path:
                return
            add_all = getattr(self, "_add_open_recording_to_group_table", None)
            extra = ""
            try:
                if callable(add_all) and getattr(getattr(self, "signal", None), "filepath", None):
                    # The whole experiment's table (Group tab): the segments
                    # with the whole recording, time course and events.
                    n, replaced, what = add_all(path, comparison=res_)
                    extra = f" — {what.split(': ', 1)[-1]}"
                    reload_ = getattr(self, "_grouptab_reload", None)
                    gts = getattr(self, "_grouptab_state", None) or {}
                    if callable(reload_) and gts.get("path") and os.path.normcase(
                            os.path.abspath(gts["path"])) == os.path.normcase(os.path.abspath(path)):
                        reload_()
                else:
                    n, replaced = append_group_row(path, group_row(
                        res_.subject, res_.filepath, res_.segs, res_.metrics,
                        template=res_.template, flags=res_.flags, sex=_sex()))
            except Exception as exc:
                messagebox.showerror("Group table", str(exc), parent=win)
                return
            # The Group tab tests one pair A vs B: unless one was chosen
            # there, start from this comparison's reference vs the first
            # segment compared with it (the group table's tags are the same
            # unique_tags as res_.tags).
            gst = getattr(self, "_grouptab_state", None)
            if gst is not None and not (gst.get("a") and gst.get("b")) and res_.pairs:
                j, k = res_.pairs[0]
                gst["a"], gst["b"] = res_.tags[j], res_.tags[k]
            # The group Poincaré below: this table when the Group tab has none.
            self._cmp_group_added = path
            self._compare_group_refresh(force=True)
            # No count here: the group card below says how many animals the
            # table holds (a count in this line went stale beside it).
            _done(f"{res_.subject or 'recording'} {'updated in' if replaced else 'added to'} "
                  f"{os.path.basename(path)}{extra}")

        run_btn.configure(command=_run_compare)
        lbl_exp = ctk.CTkLabel(res, text="", font=FONT_SMALL, text_color=MUTED,
                               anchor="w", justify="left")
        _export_btns: "list[tuple[ctk.CTkButton, str]]" = []
        _prism_btn: "list[ctk.CTkButton]" = []
        # Right to left: the header packs them from its right edge. Two
        # groups, apart: the files (Excel and Prism first, in blue: the
        # exports the graphs are built from), then, past a rule, the group
        # table. Each button a little wider than its text, 8 px apart.
        for text, cmd, kind, tiptext in (
                ("+  Add to group table…", _add_to_group, "secondary",
                 "One row per recording (subject, sex, file, every metric and the "
                 "quality of each segment): the table for a paired / repeated-measures "
                 "test across animals. Every segment is stored, whatever the Δ % "
                 "reference; the pair tested is chosen in the Group card below (the "
                 "reference vs the first segment compared with it, until you change it). "
                 "Columns are named after the segment labels: use "
                 "the same labels and windows for every animal. A recording already in it is replaced. "
                 "Its whole-recording metrics, time course, annotations and event-locked "
                 "results go to the same table, for the Group tab."),
                ("Figures…", _export_figures, "secondary",
                 "The RR and HR tachograms and the Poincaré plots, 300 dpi PNG or vector PDF / SVG"),
                ("Copy table", _copy_table, "secondary",
                 "The metric table as tab-separated text: paste it into Excel or Prism"),
                ("Prism…", _export_prism, "accent",
                 "GraphPad Prism: the metric table, one table per metric (a column per "
                 "segment; per pair in Pairs mode), the Δ % of the main measures (one "
                 "table, then one per metric), the HR block means, the RR series and "
                 "the Poincaré pairs; the windows and quality in the project notes."),
                ("Excel…", _export_excel, "accent",
                 "Workbook: Comparison (Δ % against the reference chosen above the table), "
                 "Δ % (the main measures, one column per comparison), Quality, Summary, "
                 "Blocks, then the RR series and Poincaré pairs of each segment. "
                 "Choose .csv for the metric table only.")):
            b = ctk.CTkButton(res_hdr, text=text, width=84, command=cmd, state="disabled",
                              **{**button_style(kind), **disabled_style()})
            b.pack(side="right", padx=(SPACE_M, 0))
            if cmd is _add_to_group:
                ctk.CTkFrame(res_hdr, width=1, height=22, fg_color=BORDER2).pack(
                    side="right", padx=(SPACE_L, SPACE_XS))
            if cmd is _export_prism:
                prism_tip(self, b, tiptext)
                _prism_btn.append(b)
                bind_prism_menu(self, win, b, _export_prism_new, _export_prism_template)
            else:
                tip(b, tiptext)
            _export_btns.append((b, kind))
        ctk.CTkLabel(res_hdr, text="EXPORT", font=FONT_SECTION_HDR,
                     text_color=MUTED).pack(side="right", padx=(SPACE_L, 0))

        def _bands_text() -> str:
            return (f"Equal durations give a fair comparison  ·  LF {lf[0]:.2f}–{lf[1]:.2f} Hz  "
                    f"HF {hf[0]:.2f}–{hf[1]:.2f} Hz  ·  wheel: zoom Y  ·  {RESET_CLICK}: reset Y")

        lbl_bands = ctk.CTkLabel(res, text=_bands_text(), font=FONT_HINT, text_color=MUTED,
                                 anchor="w")
        lbl_bands.pack(fill="x", pady=(SPACE_XS, 0))

        # ── Setup kept by Save Session and a UI rebuild ───────────────────
        def _num(text: str) -> "Any":
            f = _finite(text.strip()) if isinstance(text, str) else None
            return f if f is not None else text

        def _get_setup() -> dict:
            """The rows as typed, the block length, the reference, the view
            and the jitter flag, with the windows of the comparison shown
            (or being computed: it is re-run on restore)."""
            run = _state["inflight"] or _state["run"]
            return {"rows": [[r["lbl"].get(), _num(r["lo"].get()), _num(r["hi"].get())]
                             for r in seg_rows],
                    "colors": [r["color"] for r in seg_rows],
                    "block_s": ent_block.get(), "ref": _state["ref"],
                    "stim": ent_stim.get().strip(),
                    "view": _view["mode"], "jitter": bool(self._compare_jitter),
                    "ran": run is not None,
                    "run": dict(run) if run is not None else None}

        def _apply_setup(setup: dict) -> None:
            """A normalised setup (normalize_compare_setup) into the tab; its
            comparison shown again: the kept result when it is of these
            peaks and windows (a UI rebuild), else re-run on them."""
            cols = list(setup.get("colors") or [])
            cols += [None] * (len(setup["rows"]) - len(cols))
            _set_rows([(*r, c) for r, c in zip(setup["rows"], cols)])
            ent_stim.delete(0, "end")
            if setup.get("stim"):
                ent_stim.insert(0, setup["stim"])
            ent_block.delete(0, "end")
            ent_block.insert(0, setup["block_s"])
            _state["ref"] = setup["ref"]
            self._compare_jitter = bool(setup["jitter"])
            chk_jitter.select() if self._compare_jitter else chk_jitter.deselect()
            _set_view(setup["view"])
            run = setup.get("run")
            if run is None:
                return
            res_ = self.analysis.last_comparison
            if (res_ is not None and getattr(res_, "segs", None)
                    and getattr(self.analysis, "last_comparison_basis", None) == built_for
                    and getattr(self.analysis, "last_comparison_run", None) == run):
                _state["ivl"] = getattr(self.analysis, "last_comparison_intervals", None)
                _on_done(res_.segs, [tuple(r) for r in run["rows"]], run["block_s"])
            else:
                _run_compare(run)

        self._compare_setup_getter = _get_setup
        self._compare_setup_key = _recording_key(self)
        pend = getattr(self, "_compare_pending_setup", None)
        if pend is not None and pend[0] == self._compare_setup_key:
            self._compare_pending_setup = None
            try:
                _apply_setup(pend[1])
            except Exception as exc:
                log.warning("Compare segments setup not restored: %s", exc, exc_info=True)

    # ── Group: the group Poincaré; the tests are in the Group tab ────────

    def _build_group_pointer(self: ECGApp, win) -> None:
        """The GROUP — ALL ANIMALS card: the group Poincaré of one pair A → B
        (one thin ellipse per animal, the group mean thick, and the paired
        panels) for the group table the Group tab uses, and the way to the
        Group tab (the animals, every analysis and its exports). The table is
        read when the tab is shown, never at start-up."""
        card = ctk.CTkFrame(win, **card_style())
        card.pack(fill="x", padx=PAGE_PAD_X, pady=(0, PAGE_GAP))
        body = ctk.CTkFrame(card, fg_color="transparent")
        body.pack(fill="x", padx=CARD_PAD, pady=CARD_PAD - 4)
        tip = getattr(self, "_bind_hover_tip", None) or (lambda *a, **k: None)
        hdr = ctk.CTkFrame(body, fg_color="transparent")
        hdr.pack(fill="x")
        ctk.CTkLabel(hdr, text="GROUP — ALL ANIMALS", font=FONT_SECTION_HDR,
                     text_color=MUTED).pack(side="left")
        ctk.CTkLabel(hdr, text="The tests across animals (one pair or all pairs, by group or "
                               "sex) are in the Group tab: Add to group table above, then "
                               "open it there.", font=FONT_SMALL, text_color=MUTED,
                     anchor="w").pack(side="left", padx=(SPACE_M, SPACE_M))
        tabs = getattr(self, "tabs", None)
        if tabs is not None:
            btn_open = ctk.CTkButton(hdr, text="Open the Group tab", width=0,
                                     command=self._compare_open_group_tab,
                                     **button_style("secondary"))
            btn_open.pack(side="right")
            tip(btn_open, "The Group tab, on the group table drawn here")
        btn_fig = ctk.CTkButton(hdr, text="Figure…", width=0, state="disabled",
                                command=self._save_compare_group_figure,
                                **{**button_style("secondary"), **disabled_style()})
        btn_fig.pack(side="right", padx=(0, SPACE_S))
        tip(btn_fig, "The group Poincaré (one ellipse per animal, the group mean thick) and the "
                     "before-after panels of the pair shown: 300 dpi PNG or vector PDF / SVG")

        row = ctk.CTkFrame(body, fg_color="transparent")
        row.pack(fill="x", pady=(SPACE_S, 0))
        ctk.CTkLabel(row, text="Group Poincaré", font=FONT_SMALL, text_color=TEXT).pack(
            side="left", padx=(0, SPACE_M))
        combos = []
        for sep in ("→", ""):
            cb = ctk.CTkComboBox(row, width=170, values=[""], state="readonly",
                                 command=lambda _v: self._compare_group_pair_chosen(),
                                 **combo_style())
            cb.pack(side="left", padx=(0, SPACE_XS))
            combos.append(cb)
            if sep:
                ctk.CTkLabel(row, text=sep, font=FONT_SMALL, text_color=MUTED).pack(
                    side="left", padx=(0, SPACE_XS))
        for cb in combos:
            tip(cb, "The pair drawn, A → B: the Group tab's pair by default, else this "
                    "comparison's reference and the first segment compared with it")
        lbl = ctk.CTkLabel(row, text="", font=FONT_SMALL, text_color=MUTED, anchor="w",
                           justify="left")
        lbl.pack(side="left", fill="x", expand=True, padx=(SPACE_M, 0))
        plot_card = ctk.CTkFrame(body, fg_color=CARD, corner_radius=0, height=_GROUP_PLOT_H)
        plot_card.pack_propagate(False)
        slot = CanvasSlot(plot_card, _GROUP_FIG_SIZE[0], _GROUP_FIG_SIZE[1], toolbar=False,
                          placeholder="", needs_recording=False)
        # Listed with the app's figures: a draw deferred while the tab was
        # hidden is made when it is shown (_flush_shown_slots).
        slots = getattr(self, "_slots", None)
        if isinstance(slots, dict):
            slots["compare_group"] = slot
        self._cmp_group_ui = {"a": combos[0], "b": combos[1], "lbl": lbl, "fig": btn_fig,
                              "plot": plot_card, "slot": slot, "drawn": None, "tags": {},
                              "shown": None}
        self._compare_group_refresh()

    def _compare_group_path(self: ECGApp) -> str:
        """The group table of the card: the Group tab's (an Excel file open
        there), else the one this tab last added a recording to. No table is
        remembered from an earlier session."""
        gts = getattr(self, "_grouptab_state", None)
        path = (gts or {}).get("path") or ""
        return path or getattr(self, "_cmp_group_added", "") or ""

    def _compare_open_group_tab(self: ECGApp) -> None:
        """The Group tab, on the table this card draws: when the card fell
        back on the table a recording was just added to (the Group tab had
        none open), the Group tab opens that one, so the two tabs agree."""
        from ecg.ui.tab_keys import TAB_GROUP
        path = self._compare_group_path()
        gts = getattr(self, "_grouptab_state", None) or {}
        same = bool(gts.get("path")) and bool(path) and (
            os.path.normcase(os.path.abspath(gts["path"]))
            == os.path.normcase(os.path.abspath(path)))
        if path and not same and os.path.exists(path):
            open_ = getattr(self, "_grouptab_open", None)
            if callable(open_):
                open_(path)
            else:
                # Not built yet: the Group tab reads gts["path"] when it is.
                if getattr(self, "_grouptab_state", None) is None:
                    self._grouptab_state = {}
                self._grouptab_state["path"] = path
        tabs = getattr(self, "tabs", None)
        if tabs is not None:
            tabs.set(TAB_GROUP)

    def _compare_group_sheets(self: ECGApp, path: str) -> "dict":
        """{"key", "sheets": the Animals and Group sheets} of *path*, or
        {"error": why not}; read again only when the file changed (the Group
        tab saves the animals ticked in it)."""
        try:
            st = os.stat(path)
            key = (os.path.normcase(os.path.abspath(path)), st.st_mtime_ns, st.st_size)
        except OSError:
            return {"error": f"Group table not found: {os.path.basename(path)}"}
        cache = getattr(self, "_cmp_group_cache", None)
        if cache is not None and cache.get("key") == key:
            return cache
        from ecg.io import group_data as gd
        try:
            cache = {"key": key, "sheets": gd.read_sheets(path, only=_GROUP_SHEETS)}
        except Exception as exc:
            cache = {"key": key, "error": f"{os.path.basename(path)}: {exc}"}
        self._cmp_group_cache = cache
        return cache

    def _compare_group_pair(self: ECGApp, tags: "list[str]") -> "tuple[str, str]":
        """A → B of the card: the one chosen in it (while the Group tab's pair
        stays the one it was chosen against), else the Group tab's, else this
        comparison's reference vs the first segment compared with it (as Add
        to group table), else the first two segments."""
        gts = getattr(self, "_grouptab_state", None) or {}
        group_pair = (gts.get("a") or "", gts.get("b") or "")
        mine = getattr(self, "_cmp_group_choice", None)
        if (mine is not None and mine["seen"] == group_pair and mine["a"] in tags
                and mine["b"] in tags):
            return mine["a"], mine["b"]
        self._cmp_group_choice = None
        if group_pair[0] in tags and group_pair[1] in tags and group_pair[0] != group_pair[1]:
            return group_pair
        current = getattr(self, "_current_comparison", None)
        res = current() if callable(current) else None
        if res is not None and getattr(res, "pairs", None):
            j, k = res.pairs[0]
            a, b = res.tags[j], res.tags[k]
            if a in tags and b in tags and a != b:
                return a, b
        return tags[0], tags[1]

    def _compare_group_pair_chosen(self: ECGApp) -> None:
        ui = getattr(self, "_cmp_group_ui", None)
        if ui is None:
            return
        gts = getattr(self, "_grouptab_state", None) or {}
        self._cmp_group_choice = {"a": ui["tags"].get(ui["a"].get(), ""),
                                  "b": ui["tags"].get(ui["b"].get(), ""),
                                  "seen": (gts.get("a") or "", gts.get("b") or "")}
        self._compare_group_refresh()

    def _compare_group_refresh(self: ECGApp, force: bool = False) -> None:
        """Bring the group Poincaré up to date: the table (read again when it
        changed), the pair, the animals used; drawn again only when one of
        them changed. While the tab is hidden it waits to be shown (opening
        the tab calls this again). *force*: read the table again."""
        ui = getattr(self, "_cmp_group_ui", None)
        if ui is None:
            return
        try:
            if not ui["lbl"].winfo_exists():
                return
        except tk.TclError:
            return
        tabs = getattr(self, "tabs", None)
        try:
            hidden = tabs is not None and tabs.get() != TAB_COMPARE
        except Exception:
            hidden = False
        if hidden:
            return
        if force:
            self._cmp_group_cache = None
        from ecg.io import group_data as gd
        from ecg.ui.group_figure import draw_group_figure

        def _combos(choices: "list[tuple[str, str]]", a: str = "", b: str = "") -> None:
            ui["tags"] = {v: t for t, v in choices}
            shown = dict(choices)
            for cb, t in ((ui["a"], a), (ui["b"], b)):
                cb.configure(values=[v for _t, v in choices] or [""],
                             state="readonly" if choices else "disabled")
                cb.set(shown.get(t, ""))

        def _enable_fig(on: bool) -> None:
            # Its look as well (a bare state change leaves it greyed).
            setter = getattr(self, "_set_btn_enabled", None)
            if callable(setter):
                setter(ui["fig"], on, "secondary")
            else:
                ui["fig"].configure(state="normal" if on else "disabled")

        def _nothing(text: str) -> None:
            ui["lbl"].configure(text=text, text_color=MUTED)
            ui["drawn"] = ui["shown"] = None
            _enable_fig(False)
            if ui["plot"].winfo_manager():
                ui["plot"].pack_forget()

        path = self._compare_group_path()
        got = self._compare_group_sheets(path) if path else {}
        # The shell's tick refreshes the open tab: nothing to do (and the
        # figure export's message kept) while nothing this card shows changed.
        gts = getattr(self, "_grouptab_state", None) or {}
        current = getattr(self, "_current_comparison", None)
        res = current() if callable(current) else None
        inputs = (path, got.get("key"), gts.get("a"), gts.get("b"), gts.get("leave_out", True),
                  gts.get("by"), str(getattr(self, "_cmp_group_choice", None)),
                  (tuple(res.tags), tuple(res.pairs[:1])) if getattr(res, "pairs", None) else None)
        if inputs == ui.get("inputs") and not force:
            return
        ui["inputs"] = inputs
        if not path:
            _combos([])
            _nothing("No group table yet: Add to group table above, or open one in the "
                     "Group tab.")
            return
        name = os.path.basename(path)
        if "error" in got:
            _combos([])
            _nothing(f"⚠  {got['error']}")
            return
        seg = got["sheets"].get(gd.SHEET_SEGMENTS)
        if seg is None or seg.empty:
            _combos([])
            _nothing(f"{name} has no segments yet (no Group sheet): Add to group table "
                     "above.")
            return
        choices = segment_choices(seg)
        if len(choices) < 2:
            _combos([])
            _nothing(f"{name} holds fewer than two segments: no pair to draw.")
            return
        a, b = self._compare_group_pair([t for t, _v in choices])
        _combos(choices, a, b)
        if a == b:
            _nothing(f"Choose two different segments · table: {name}")
            return
        leave_out = bool(gts.get("leave_out", True))
        # The Group tab's By (By group by default, as there): an animal it
        # leaves out for having no group or sex is left out here too.
        from ecg.io import group_compare as gc
        by = gts.get("by") or gc.BY_GROUP
        try:
            rows, out = group_poincare_data(got["sheets"], a, b, leave_out, by)
        except ValueError as exc:
            _nothing(f"⚠  {exc} · table: {name}")
            return
        except Exception as exc:
            log.warning("group Poincaré: %s", exc, exc_info=True)
            _nothing(f"⚠  {name}: {exc}")
            return
        extra = []
        if out["unticked"]:
            extra.append(f"{out['unticked']} unticked")
        if out["ungrouped"]:
            extra.append(f"{out['ungrouped']} " + ("of unknown sex" if by == gc.BY_SEX
                                                    else "without a group"))
        if out["to_check"]:
            extra.append(f"{out['to_check']} to check")
        tail = " (left out: " + ", ".join(extra) + ")" if extra else ""
        if out.get("pooled"):
            tail += " · no " + ("sex" if by == gc.BY_SEX else "group") + " set: all ticked animals"
        tail += f" · table: {name}"
        n = len(rows)
        if n < 2:
            _nothing(f"Only {n} animal{'s' if n != 1 else ''} with a mean RR, SD1 and SD2 for "
                     f"both {a} and {b} (2 needed){tail}")
            return
        ui["lbl"].configure(text=f"n = {n} animals{tail}", text_color=MUTED)
        _enable_fig(True)
        if not ui["plot"].winfo_manager():
            ui["plot"].pack(fill="x", pady=(SPACE_S, 0))
        shown = dict(choices)
        names = tuple(shown[t].split(" · ", 1)[-1] for t in (a, b))
        idx = self._compare_group_color_index(res, a, b)
        colors = tuple(color_value(i) for i in idx)
        ui["shown"] = (rows, a, b, names, path, colors, idx)
        sig = (got["key"], a, b, leave_out, by, colors, tuple(map(str, rows.index)))
        if sig != ui["drawn"]:
            ui["drawn"] = sig
            ui["slot"].update(lambda fig: draw_group_figure(fig, rows, a, b, names, colors))

    @staticmethod
    def _compare_group_colors(res: "Any", a: str, b: str) -> "tuple[str, str]":
        """A and B in the colours this comparison gives them above (Pre blue,
        Post orange...: a segment keeps its colour down the page); a segment
        it does not hold, in the colour of its place (A blue, B orange)."""
        idx = CompareSegmentsMixin._compare_group_color_index(res, a, b)
        return tuple(color_value(i) for i in idx)

    @staticmethod
    def _compare_group_color_index(res: "Any", a: str, b: str) -> "tuple[str, str]":
        """The colours of _compare_group_colors, as chosen ("segK" or
        "#rrggbb", color_value): an export draws them again in the
        palette's colours on white. A segment of the comparison in the
        colour it has there, another in the colour of its place."""
        tags = list(getattr(res, "tags", None) or [])
        chosen = getattr(res, "colors", None)
        specs = (segment_color_slots(list(chosen)) if chosen and len(chosen) == len(tags)
                 else segment_color_slots([None] * len(tags)))
        return tuple(specs[tags.index(t)] if t in tags else f"seg{k % SEG_PALETTE_N}"
                     for k, t in enumerate((a, b)))

    def _save_compare_group_figure(self: ECGApp) -> None:
        """The group Poincaré shown, 300 dpi PNG or vector PDF / SVG."""
        ui = getattr(self, "_cmp_group_ui", None)
        if ui is None or ui["shown"] is None:
            return
        from ecg.ui.group_figure import draw_group_figure
        rows, a, b, names, table, _colors, idx = ui["shown"]
        parent = ui["lbl"].winfo_toplevel()
        out = filedialog.asksaveasfilename(
            parent=parent, title="Save the group Poincaré",
            defaultextension=".png", initialfile=f"group_poincare_{a}_vs_{b}.png",
            initialdir=os.path.dirname(table) or None,
            filetypes=[("PNG image (300 dpi)", "*.png"), ("PDF (vector)", "*.pdf"),
                       ("SVG (vector)", "*.svg"), ("All files", "*.*")])
        if not out:
            return
        fig = Figure(figsize=_GROUP_FIG_SIZE, dpi=300, facecolor="white", layout="constrained")
        try:
            # On white whatever the theme on screen.
            with publication_style():
                colors = tuple(color_value(i) for i in idx)
                draw_group_figure(fig, rows, a, b, names, colors)
                fig.savefig(out, dpi=300, facecolor="white", bbox_inches="tight")
        except Exception as exc:
            messagebox.showerror("Group Poincaré", str(exc), parent=parent)
            return
        finally:
            plt.close(fig)
        ui["lbl"].configure(text=f"✓  figure → {os.path.basename(out)}", text_color=GREEN)
