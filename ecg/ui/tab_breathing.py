# -*- coding: utf-8 -*-
"""
ecg.ui.tab_breathing
--------------------
The Breathing tab (still being developed): the breaths found as the bursts of
fast activity between the beats (ecg.experimental.respiration), with the
settings auto-tuned for the recording, their summary, the trace with the
bursts, the activity envelope, the breathing rate over the recording (with
the heart rate) and the distribution of the breath intervals.

The breaths are kept in app.analysis.breathing for Compare segments (its
Breathing rows) and take no part in the other analyses. The session keeps
the settings they were found with, the decisions and the edits; the breaths
are found again with them when the tab opens. Mixin of ECGApp (see ecg/ui/app.py).
"""
from __future__ import annotations

import csv
import logging
import threading
import tkinter as tk
from typing import TYPE_CHECKING, Any, Optional, Sequence

import customtkinter as ctk  # type: ignore[import-untyped]
import numpy as np

from ecg.experimental import breath_eval
from ecg.experimental import breath_hr as bh
from ecg.experimental import respiration as resp
from ecg.io.breathing_export import rr_options, rr_options_key
from ecg.ui import theme as th
from ecg.ui.freshness import COMPUTING, NOT_COMPUTED, OUT_OF_DATE, UP_TO_DATE
from ecg.ui.hover_layer import layer_for
from ecg.ui.plots import CanvasSlot
from ecg.ui.tab_keys import TAB_BREATHING
from ecg.ui.popover import Popover
from ecg.ui.theme import (
    BG, BLUE, BORDER2, combo_style, FONT_BADGE, FONT_HINT, FONT_SMALL, MUTED,
    ORANGE, PAGE_PAD_X, PAGE_PAD_Y, SPACE_M, SPACE_S, SPACE_XS, TEXT, button_style, card_style, input_style,
    cell_style, FONT_KPI_LABEL, FONT_KPI_VALUE,
)
from ecg.ui.widgets import PillGroup

# pyright: reportGeneralTypeIssues=false
if TYPE_CHECKING:
    from ecg.ui.app import ECGApp

log = logging.getLogger("ecg")

VIEW_S = 10.0           # seconds of trace shown at a time (by default)
VIEW_SPANS = (("2 s", 2.0), ("5 s", 5.0), ("10 s", 10.0), ("30 s", 30.0), ("1 min", 60.0))
VIEW_MIN_S, VIEW_MAX_S = 1.0, 120.0     # the wheel zooms the trace within these
RATE_SMOOTH = 9         # breaths in the running median of the rate line
TEXT_DARK = "#3C4043"     # breaths removed by the user (× on the activity)
NOISE_COL = "#5F6368"    # rejected candidates (the noisy regions' grey of Detection)

# The three views of the plot card: one or two graphs at a time.
V_TRACE, V_RATE, V_DIST, V_EVT = "Trace", "Rate over time", "Distributions", "Around events"
V_PHASE = "HR per breath"
V_SWING = "Swing vs rate"
VIEWS = (V_TRACE, V_RATE, V_DIST, V_PHASE, V_SWING, V_EVT)
SWING_MIN_CYCLES = 10   # Swing vs rate: fewer points than this is not drawn
EVT_PRE_S, EVT_POST_S = 30.0, 60.0      # Around events: the windows' defaults (s)
# Rate over time: the span shown (None: the whole recording)
RATE_SPANS = (("All", None), ("30 min", 1800.0), ("10 min", 600.0), ("2 min", 120.0))
RATE_MIN_SPAN = 20.0    # the closest the mouse wheel zooms (s)

# (key of breath_metrics, tile label, unit, format)
_TILES = (
    ("br_n", "Breaths", "", "{:.0f}"),
    ("br_rate", "Rate (median)", "/min", "{:.0f}"),
    ("br_iv_cv", "Interval CV", "%", "{:.1f}"),
    ("br_iv_rmssd", "Interval RMSSD", "ms", "{:.0f}"),
    ("br_burst_ms", "Burst duration", "ms", "{:.0f}"),
    ("rsa_bpm", "HR swing / breath", "bpm", "{:.1f}"),
    ("rsa_plv", "Breath–HR coupling", "", "{:.2f}"),
    ("br_hf_ms2", "HF at breathing rate", "ms²", "{:.2f}"),
    ("review", "Doubts", "", "{:.0f}"),
)

_COUPLING_TILES = ("rsa_bpm", "rsa_plv", "br_hf_ms2")      # filled by _show_breathing_coupling

LONG_RULE = f"interval ≥ {resp.LONG_FACTOR:g}× the median of the ~9 around it"
LARGE_RULE = f"burst ≥ {resp.LARGE_FACTOR:g}× the median amplitude"
KIND_NAME = {"interval": "long interval", "burst": "large burst"}
FLAG_COL = "#B26A00"      # a doubt (amber, dark)
ANNOTATE = ("Off", "Breath", "Noise")    # what a click / a drag on the trace does
NOISE_MIN_S = 0.05        # a shorter drag in Noise mode is a click
BR_REFIND_MS = 600        # the breaths found again this long after the noise changed

HELP = (
    "Experimental: check the shaded bursts on your recordings (sampling rate "
    "≥ ~400 Hz).\n\n"
    "Breaths are found as the bursts of fast activity between the beats (the "
    "respiratory muscles' EMG): the band-passed signal, the average beat taken "
    "off (Subtract beat; unticked: the beats blanked out), gives an activity "
    "envelope; each of its peaks is a breath. Left out, the breaths found again "
    "without them: the noise stretches you mark, the gaps of missing samples, and "
    "the movements (activity far above its usual level for longer than a breath; "
    "the status line says how many: mark them as noise to see them).\n\n"
    "Auto-tune picks, for this recording, the blanking around the beats, the band "
    "with the clearest breathing rhythm (among the bands that agree on the rhythm) "
    "and the sensitivity k giving one regular burst per cycle. Find breaths uses "
    "the settings as typed (lower k finds weaker bursts). On the tab head, ● the "
    "breaths were found on the current peaks, ◆ on earlier ones (Find breaths "
    "again).\n\n"
    "Doubts: the breathing is irregular at places, and two rules point them out: a "
    "long interval (at least "
    f"{resp.LONG_FACTOR:g}× the median of the ~9 intervals around it: a missed burst, a "
    "gap) and a large burst (at least "
    f"{resp.LARGE_FACTOR:g}× the median amplitude: a deep breath, or noise from a "
    "movement or the cable). Every breath stays in the analysis: the Doubts bar "
    "only shows where they are (◀ ▶, or a click on the Doubts tile); what you see "
    "there you settle by annotating (a doubt in noise no longer counts).\n\n"
    "Annotate (Trace view): Breath — a click where a breath was missed adds one, on "
    "the top of the activity nearby that is not a breath yet; a click on a breath "
    "(its dot) removes it. Between two breaths close together, zoom in, or "
    "Shift+click: the breath is added exactly where you click. "
    "Noise — drag over a stretch too noisy to trust: its breaths leave every "
    "statistic, the intervals touching it leave the interval statistics; a click "
    "on a noise stretch removes it. Undo takes back the last one. The annotations "
    "are kept by time: they apply again when the breaths are found with other "
    "settings, and every count, Compare segments, the Group table and the CSV use "
    "them. Once you added or removed breaths, the bar says how much correcting the "
    "detection needed: the share of your breaths it found, and of its own the "
    "share you kept.\n\n"
    "HR per breath: every breath cycle is stretched to the same "
    "length and the heart rate averaged over them, so you see whether the heart "
    "speeds up and slows down with each breath (the respiratory sinus arrhythmia). "
    "Breath\u2013HR coupling is how alike that swing is from one cycle to the next: "
    "0 on average when the two are unrelated (so no shuffled control is needed), 1 "
    "when the heart rate peaks at the same point of every cycle. It says the two go "
    "together, not that one drives the other: the breathing is read on the ECG "
    "trace, so a movement stirs both at once.\n\n"
    "Swing vs rate: one point per breath cycle, its swing against its own "
    "breathing rate, with the straight line through the points. The swing follows "
    "the breathing rate on its own \u2014 slower breathing leaves the vagus longer to "
    "act, so the swing grows without the vagal drive changing \u2014 so two conditions "
    "that breathe at different rates cannot be compared on the swing alone. A clear "
    "slope here means the rate has to be taken into account; a flat cloud means it "
    "can be set aside. HF power at the breathing rate is not given for a stretch "
    "where the breathing is past half the heart rate: one interval per beat cannot "
    "carry it, and the tile says how much was left out for that reason.\n\n"
    "Keys: A add the possible breath (circled in orange in a long interval), "
    "◀ ▶ the previous / next doubt (when none was flagged: the trace, one "
    "window).\n\n"
    "Save Session keeps the settings and your annotations; the breaths are found "
    "again with them when the tab opens."
)


def recording_inputs(app: "Any") -> "tuple[np.ndarray, float, np.ndarray, float]":
    """(raw trace, fs, accepted R peaks, time of its first sample) of the
    recording open; ValueError when there is none or no beats yet."""
    x = app.signal.raw
    rp = app.detection.rpeaks_ok
    if x is None or not len(x):
        raise ValueError("Open a recording first.")
    if rp is None or not len(rp):
        raise ValueError("Detect the beats first (Detect Peaks): the breaths are looked "
                         "for between them.")
    t = app.signal.time
    t0 = float(t[0]) if t is not None and len(t) else 0.0
    return np.asarray(x, dtype=np.float64), float(app.signal.fs), np.asarray(rp), t0


class _Same:
    """Equal only to a wrapper of the very same object (kept alive, so its
    id cannot be taken by another one meanwhile)."""
    __slots__ = ("obj",)

    def __init__(self, obj: Any) -> None:
        self.obj = obj

    def __eq__(self, other: object) -> bool:
        return isinstance(other, _Same) and other.obj is self.obj

    __hash__ = None  # type: ignore[assignment]


def _figure_key(*args: Any) -> tuple:
    """What a figure is drawn from, in a form compared later: values copied
    (an object changed in place does not compare equal to what it was),
    a long array (the trace) by identity."""
    def key(a: Any, depth: int = 0) -> Any:
        if a is None or isinstance(a, (str, int, float, bool, complex)):
            return a
        if isinstance(a, np.generic):
            return a.item()
        if isinstance(a, np.ndarray):
            if a.size > 200_000 or a.dtype == object:
                return ("nd", _Same(a), a.shape)
            return ("nd", a.shape, a.dtype.str, a.tobytes())
        if depth > 6:
            return _Same(a)
        if isinstance(a, (list, tuple)):
            return (type(a).__name__, tuple(key(v, depth + 1) for v in a))
        if isinstance(a, dict):
            return ("dict", tuple((key(k, depth + 1), key(v, depth + 1)) for k, v in a.items()))
        fields = getattr(a, "__dict__", None)
        if fields is None and hasattr(a, "__slots__"):
            fields = {n: getattr(a, n, None) for n in a.__slots__}
        if isinstance(fields, dict):
            return (type(a).__qualname__, key(fields, depth + 1))
        return _Same(a)
    return tuple(key(a) for a in args)


def _events(app: "Any") -> "dict[str, Any]":
    """The annotations of the recording, in the trace's time (the stand-in
    apps of the tests may have none). Only them: the Spike2 marker channels
    and the noisy regions crowded the breaths out."""
    an = getattr(app, "analysis", None)
    return {"ann": list(getattr(an, "annotations", None) or ())}


def _draw_events(ax: Any, ev: "Optional[dict]", lo: float, hi: float, labels: bool = True) -> int:
    """The annotations (shaded, labelled) between *lo* and *hi*; returns how many."""
    if not ev:
        return 0
    P = th.PLOT
    n = 0
    for a in ev.get("ann", ()):
        ts, te = float(a.get("t_start", 0.0)), float(a.get("t_end", a.get("t_start", 0.0)))
        if te < lo or ts > hi:
            continue
        col = a.get("color") or th.ORANGE_DARK
        ax.axvspan(ts, max(te, ts), color=col, alpha=0.10, lw=0, zorder=0)
        ax.axvline(ts, color=col, lw=1.2, alpha=0.85, zorder=6)
        if te > ts:
            ax.axvline(te, color=col, lw=0.7, ls="--", alpha=0.5, zorder=6)
        if labels and a.get("label"):
            ax.text(max(ts, lo), 1.0, " " + str(a["label"]), transform=ax.get_xaxis_transform(),
                    ha="left", va="top", fontsize=7, color=col, fontweight="bold", zorder=8,
                    clip_on=True, bbox=dict(boxstyle="round,pad=0.15", fc=P["axes"], ec=col,
                                            alpha=0.85, lw=0.6))
        n += 1
    return n


def _style(ax: Any) -> None:
    P = th.PLOT
    ax.set_facecolor(P["axes"])
    ax.grid(True, color=P["grid"], lw=0.5)
    ax.tick_params(colors=P["muted"], labelsize=8)
    ax.yaxis.label.set_color(P["text"])
    ax.xaxis.label.set_color(P["text"])
    ax.title.set_color(P["text"])
    for s in ax.spines.values():
        s.set_color(P["border"])


def _cand_look(c: dict, noisy: bool) -> "tuple[str, str]":
    """(colour, text) of a doubt: still one, or in a noise stretch."""
    if noisy:
        return NOISE_COL, "in noise"
    return FLAG_COL, KIND_NAME[c["kind"]] + " ?"


def _legend(ax: Any, handles: "Optional[list]" = None) -> None:
    P = th.PLOT
    h, l_ = ax.get_legend_handles_labels()
    if handles:
        h = h + handles
        l_ = l_ + [x.get_label() for x in handles]
    if h:
        ax.legend(h, l_, loc="lower right", bbox_to_anchor=(1.0, 1.0), fontsize=7,
                  frameon=False, labelcolor=P["text"], ncol=len(h), borderaxespad=0.2)


def _cand_handles() -> list:
    from matplotlib.patches import Patch
    return [Patch(fc="none", ec=FLAG_COL, hatch="///", label="doubt"),
            Patch(fc=NOISE_COL, alpha=0.25, ec=NOISE_COL, hatch="xx", label="noise")]


TRACE_MAX_PTS = 12000    # a wide trace is drawn as the min and max of each bin


def _minmax(t: np.ndarray, y: np.ndarray, n: int = TRACE_MAX_PTS
            ) -> "tuple[np.ndarray, np.ndarray]":
    """*t*, *y*, or for more than *n* points the min and max of n / 2 bins
    (each spike kept, a minute of trace drawn as fast as ten seconds)."""
    if len(y) <= n:
        return t, y
    k = len(y) // (n // 2)
    m = (len(y) // k) * k
    yb = y[:m].reshape(-1, k)
    tb = t[:m].reshape(-1, k)
    lo, hi = yb.argmin(axis=1), yb.argmax(axis=1)
    first = np.minimum(lo, hi)
    second = np.maximum(lo, hi)
    rows = np.arange(len(yb))
    tt = np.column_stack([tb[rows, first], tb[rows, second]]).ravel()
    yy = np.column_stack([yb[rows, first], yb[rows, second]]).ravel()
    return tt, yy


def draw_trace(fig: Any, res: "resp.Breaths", x: np.ndarray, fs: float, t0: float,
               view: float, cands: "Sequence[dict]" = (), review: "Sequence[dict]" = (),
               current: "Optional[dict]" = None, ev: "Optional[dict]" = None,
               edits: "Sequence[dict]" = (), width: float = VIEW_S) -> None:
    """The ECG with the bursts (shaded) and the activity envelope with one dot
    per breath, *view* .. *view* + *width* s from the trace start; the flagged
    doubts, the noise stretches and the annotations."""
    P = th.PLOT
    gs = fig.add_gridspec(2, 1, height_ratios=(1.15, 1.0))
    ax1 = fig.add_subplot(gs[0])
    ax2 = fig.add_subplot(gs[1], sharex=ax1)
    dur = len(x) / fs
    a = max(0.0, min(view, dur - width))
    b = min(dur, a + width)
    i0, i1 = int(a * fs), int(b * fs)
    ax1.plot(*_minmax(t0 + np.arange(i0, i1) / fs, x[i0:i1]), lw=0.5, color=P["raw"])
    shown = (res.t_off >= a) & (res.t_on <= b)
    for on, off in zip(res.t_on[shown], res.t_off[shown]):
        ax1.axvspan(t0 + on, t0 + off, color=th.ORANGE, alpha=0.22, lw=0, zorder=0)
    spans = resp.noise_spans(review)
    for na, nb in spans:
        if nb < a or na > b:
            continue
        for ax in (ax1, ax2):
            ax.axvspan(t0 + na, t0 + nb, fc=NOISE_COL, alpha=0.18, ec=NOISE_COL,
                       hatch="xx", lw=0.8, zorder=1)
    for c in cands:
        if c["t_end"] < a or c["t"] > b:
            continue
        noisy = resp.in_noise(c, spans)
        col, text = _cand_look(c, noisy)
        cur = current is not None and current["kind"] == c["kind"] and current["t"] == c["t"]
        lw = 2.2 if cur else 0.9
        if not noisy:
            for ax in (ax1, ax2):
                ax.axvspan(t0 + c["t"], t0 + c["t_end"], zorder=1, fc="none", ec=col,
                           hatch="///", lw=lw)
        ax1.text(t0 + (c["t"] + c["t_end"]) / 2, 0.97, text, transform=ax1.get_xaxis_transform(),
                 ha="center", va="top", fontsize=8, fontweight="bold", color=col, zorder=9,
                 bbox=dict(boxstyle="round,pad=0.15", fc=P["axes"], ec=col if cur else "none",
                           alpha=0.9, lw=1.0))
    ax1.set_ylabel("ECG")
    m = (res.env_t >= a) & (res.env_t <= b)
    base = float(np.median(res.envelope))
    ax2.plot(t0 + res.env_t[m], res.envelope[m], lw=0.6, color=P["muted"],
             label="EMG activity")
    ax2.plot(t0 + res.env_t[m], res.smooth[m] + base, lw=1.2, color=P["signal"],
             label="smoothed")
    pm = (res.t_peak >= a) & (res.t_peak <= b)
    man = res.manual if len(res.manual) == res.n else np.zeros(res.n, bool)
    found = pm & ~man
    ax2.plot(t0 + res.t_peak[found], np.interp(res.t_peak[found], res.env_t, res.smooth) + base,
             "o", ms=4, color=th.CHART["ORANGE_DARK"], label="breath (top of its burst)")
    added = pm & man
    if added.any() or any(e.get("op") == "add" for e in edits):
        ax2.plot(t0 + res.t_peak[added],
                 np.interp(res.t_peak[added], res.env_t, res.smooth) + base, "o", ms=7,
                 mfc="none", mew=1.8, color=th.GREEN, label="added by you", zorder=10)
        for p in res.t_peak[added]:
            ax1.axvline(t0 + p, color=th.GREEN, lw=1.0, alpha=0.8, zorder=4)
    # removed and not put back (a breath added there since shows as added)
    gone = [float(e["t"]) for e in edits
            if e.get("op") == "remove" and a <= float(e.get("t", -1)) <= b
            and not (res.n and np.min(np.abs(res.t_peak - float(e["t"]))) <= resp.EDIT_MATCH_S)]
    if gone or any(e.get("op") == "remove" for e in edits):
        g = np.asarray(gone, dtype=float)
        ax2.plot(t0 + g, np.interp(g, res.env_t, res.smooth) + base if len(g) else g, "x",
                 ms=8, mew=2.0, color=TEXT_DARK, label="removed by you", zorder=10)
        for p in g:
            ax1.axvline(t0 + p, color=TEXT_DARK, lw=1.0, ls=":", alpha=0.8, zorder=4)
    maybe = [float(c["maybe"]) for c in cands
             if c.get("maybe") is not None and a <= c["maybe"] <= b
             and not resp.in_noise(c, spans)]
    if maybe:
        g = np.asarray(maybe)
        ax2.plot(t0 + g, np.interp(g, res.env_t, res.smooth) + base, "o", ms=9, mfc="none",
                 mew=1.6, ls="none", color=FLAG_COL, label="possible breath ?", zorder=10)
        for p in g:
            ax1.axvline(t0 + p, color=FLAG_COL, lw=1.0, ls="--", alpha=0.9, zorder=4)
    ax2.set_ylabel("Activity")
    ax2.set_xlabel("Time (s)")
    for ax in (ax1, ax2):
        _draw_events(ax, ev, t0 + a, t0 + b, labels=ax is ax1)
        _style(ax)
    from matplotlib.patches import Patch
    _legend(ax1, [Patch(fc=th.ORANGE, alpha=0.3, label="breath (burst)")] + _cand_handles())
    _legend(ax2)
    ax1.tick_params(labelbottom=False)
    ax1.set_xlim(t0 + a, t0 + b)


def rate_trend(res: "resp.Breaths", n: int = RATE_SMOOTH,
               review: "Sequence[dict]" = ()) -> "tuple[np.ndarray, np.ndarray]":
    """(time, breaths / min): the running median of *n* breaths of the rate,
    the line of the rate over time (one breath's rate jumps too much to
    read)."""
    t_r, rate = resp.rate_series(res, review)
    if len(rate) < 3:
        return t_r, rate
    from scipy.ndimage import median_filter
    return t_r, median_filter(rate, size=min(n, len(rate)), mode="nearest")


def draw_rate(fig: Any, res: "resp.Breaths", t0: float, view: float = 0.0,
              rpeaks: "Optional[np.ndarray]" = None, fs: float = 1.0,
              cands: "Sequence[dict]" = (), review: "Sequence[dict]" = (),
              ev: "Optional[dict]" = None,
              span: "Optional[tuple[float, float]]" = None,
              show_median: bool = True, width: float = VIEW_S) -> None:
    """The breathing rate over the recording (a line: the median of
    RATE_SMOOTH breaths, over the rate of each breath, faint) with the heart
    rate, the flagged events and the annotations. One graph; the intervals
    in noise are left out. *span*: the seconds shown (from the start; None,
    all of it), the rate axis fitted to them; *show_median*: the dashed line
    of the median rate of the whole recording."""
    P = th.PLOT
    ax = fig.add_subplot(111)
    t_r, rate = resp.rate_series(res, review)
    tt, trend = rate_trend(res, review=review)
    lo_t, hi_t = t0, t0 + float(res.env_t[-1]) if len(res.env_t) else t0 + 1.0
    if span is not None:
        lo_t, hi_t = t0 + span[0], t0 + span[1]
    if len(rate):
        ax.plot(t0 + t_r, rate, lw=0.5, color=P["signal"], alpha=0.25,
                label="each breath (60 / its interval)")
        ax.plot(t0 + tt, trend, lw=1.8, color=P["signal"],
                label=f"breathing rate (median of {RATE_SMOOTH} breaths)")
        if show_median:
            # Of the rates drawn: the excluded intervals left out, as above.
            med_rate = float(np.median(rate))
            ax.axhline(med_rate, ls="--", lw=0.8, color=P["muted"], alpha=0.8)
            ax.text(1.0, med_rate, " median", transform=ax.get_yaxis_transform(),
                    ha="left", va="center", fontsize=7, color=P["muted"], clip_on=False)
        seen = (t0 + t_r >= lo_t) & (t0 + t_r <= hi_t)
        q1, q99 = np.percentile(rate[seen] if seen.sum() >= 3 else rate, [1, 99])
        pad = 0.15 * max(1e-6, q99 - q1)
        ax.set_ylim(max(0.0, q1 - pad), q99 + 2.2 * pad)
    ax.axvspan(t0 + view, t0 + view + width, color=P["grid"], alpha=0.6, lw=0, zorder=0)
    spans = resp.noise_spans(review)
    for na, nb in spans:
        ax.axvspan(t0 + na, t0 + nb, fc=NOISE_COL, alpha=0.18, ec=NOISE_COL, hatch="xx",
                   lw=0.5, zorder=1)
    for c in cands:
        noisy = resp.in_noise(c, spans)
        col, _text = _cand_look(c, noisy)
        mk = "v" if c["kind"] == "burst" else "|"
        ax.plot([t0 + c["t"]], [0.97], mk, transform=ax.get_xaxis_transform(), ms=9,
                mew=2, color=col, mfc=col if noisy else "none", zorder=9, clip_on=False)
    from matplotlib.lines import Line2D
    extra = [Line2D([], [], ls="none", marker="v", color=FLAG_COL, ms=7, label="large burst"),
             Line2D([], [], ls="none", marker="|", mew=2, color=FLAG_COL, ms=9,
                    label="long interval"),
             Line2D([], [], ls="none", marker="|", mew=2, color=NOISE_COL, ms=9,
                    label="in noise")]
    ax.set_ylabel("Breaths / min")
    ax.set_xlabel("Time (s)  ·  click to see the trace there")
    if rpeaks is not None and len(rpeaks) > 2:
        rp = np.asarray(rpeaks, dtype=float)
        hr = 60.0 * fs / np.diff(rp)
        ok_ = (hr > 0) & np.isfinite(hr)
        tw = ax.twinx()
        th_ = t0 + rp[1:][ok_] / fs
        hr = hr[ok_]
        step = max(1, len(hr) // 3000)
        k = max(1, int(5.0 / max(1e-9, np.median(np.diff(rp)) / fs)))
        from scipy.ndimage import median_filter
        tw.plot(th_[::step], median_filter(hr, size=k, mode="nearest")[::step], lw=1.0,
                color=P["threshold"], alpha=0.8, label="heart rate (5 s median)")
        tw.set_ylabel("HR (bpm)", color=P["threshold"])
        tw.tick_params(colors=P["muted"], labelsize=8)
        for s in tw.spines.values():
            s.set_color(P["border"])
        extra += tw.get_legend_handles_labels()[0]
    _draw_events(ax, ev, lo_t, hi_t)
    _style(ax)
    _legend(ax, extra)
    ax.set_xlim(lo_t, hi_t)


def draw_distributions(fig: Any, res: "resp.Breaths", cands: "Sequence[dict]" = (),
                       review: "Sequence[dict]" = ()) -> None:
    """The breath intervals and the burst amplitudes (log scale), each with
    the threshold that flags an event: the two rules, drawn."""
    P = th.PLOT
    ax = fig.add_subplot(121)
    bx = fig.add_subplot(122)
    n_c = {k: [0, 0] for k in ("interval", "burst")}     # [flagged, in noise]
    spans = resp.noise_spans(review)
    for c in cands:
        n_c[c["kind"]][0] += 1
        if resp.in_noise(c, spans):
            n_c[c["kind"]][1] += 1
    iv = res.intervals * 1000.0
    if len(iv):
        med = float(np.median(iv))
        hi = max(float(np.percentile(iv, 99.5)) * 1.1, resp.LONG_FACTOR * med * 1.15)
        ax.hist(iv[iv <= hi], bins=60, color=P["signal"], alpha=0.8)
        ax.axvline(med, ls="--", lw=0.9, color=P["muted"])
        ax.axvline(resp.LONG_FACTOR * med, lw=1.6, color=FLAG_COL)
        ax.text(med, 1.0, "median ", transform=ax.get_xaxis_transform(), ha="right",
                va="top", fontsize=7, color=P["muted"])
        # The rule is local (each interval against the ~9 around it): this
        # line is its whole-recording reference, and says so.
        ax.text(resp.LONG_FACTOR * med, 0.97,
                f" {resp.LONG_FACTOR:g}× the overall median (reference)\n"
                f" each interval is flagged at ≥ {resp.LONG_FACTOR:g}×\n"
                " the median of the ~9 around it",
                transform=ax.get_xaxis_transform(), ha="left", va="top", fontsize=7,
                color=FLAG_COL)
        ax.set_xlim(0, hi)
    ax.set_title(f"Intervals between breaths  ·  long: {n_c['interval'][0]} flagged, "
                 f"{n_c['interval'][1]} in noise", loc="left", fontsize=9)
    ax.set_xlabel("Breath interval (ms)")
    ax.set_ylabel("Count")
    amp = res.amplitude if len(res.amplitude) == res.n else res.prominence
    amp = amp[np.isfinite(amp) & (amp > 0)]
    if len(amp) > 1:
        ma = float(np.median(amp))
        lo_, hi_ = float(amp.min()), max(float(amp.max()), resp.LARGE_FACTOR * ma) * 1.1
        bx.hist(amp, bins=np.geomspace(lo_, hi_, 60), color=P["muted"], alpha=0.8)
        bx.set_xscale("log")
        bx.axvline(ma, ls="--", lw=0.9, color=P["muted"])
        bx.axvline(resp.LARGE_FACTOR * ma, lw=1.6, color=FLAG_COL)
        bx.text(ma, 1.0, "median ", transform=bx.get_xaxis_transform(), ha="right",
                va="top", fontsize=7, color=P["muted"])
        bx.text(resp.LARGE_FACTOR * ma, 0.97,
                f" flagged: ≥ {resp.LARGE_FACTOR:g}× the median",
                transform=bx.get_xaxis_transform(), ha="left", va="top", fontsize=7,
                color=FLAG_COL)
        from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter
        bx.xaxis.set_major_locator(LogLocator(subs=(1.0, 2.0, 5.0)))
        bx.xaxis.set_major_formatter(FuncFormatter(lambda v, _p: f"{v:g}"))
        bx.xaxis.set_minor_formatter(NullFormatter())
    bx.set_title(f"Burst amplitudes  ·  large: {n_c['burst'][0]} flagged, "
                 f"{n_c['burst'][1]} in noise", loc="left", fontsize=9)
    bx.set_xlabel("Burst amplitude (EMG activity, log scale)")
    bx.set_ylabel("Count")
    for a_ in (ax, bx):
        _style(a_)


def events_in_trace(annotations: "Sequence[dict]", label: str, t0: float
                    ) -> "tuple[list[tuple[float, str]], list[float], np.ndarray]":
    """(the events of the label filter: (onset, label) in s from the trace
    start; the starts of the other annotations; each event's duration, s).
    The onset is the annotation's start ("All": every annotation)."""
    from ecg.ui.event_locked_view import other_annotation_onsets, select_events
    ev = select_events(annotations, label)
    others = other_annotation_onsets(annotations, ev)
    dur = []
    for o, lab in ev:
        d = [float(a.get("t_end", o)) - float(a.get("t_start", o)) for a in annotations
             if abs(float(a.get("t_start", -1e18)) - o) < 1e-6
             and str(a.get("label") or "") == lab]
        dur.append(max(0.0, max(d)) if d else 0.0)
    return ([(o - t0, lab) for o, lab in ev], [o - t0 for o in others],
            np.asarray(dur, dtype=float))


def draw_around_events(fig: Any, er: "Optional[bh.EventResponse]", message: str = "") -> None:
    """The breathing rate (and the heart rate) around each event: one faint
    line per event, the median ± MAD over them, the onset at 0 and the
    median duration of the events shaded; the test of the change in each
    title. *er* None: *message* alone."""
    P = th.PLOT
    if er is None:
        ax = fig.add_subplot(111)
        ax.axis("off")
        ax.text(0.5, 0.5, message, ha="center", va="center", fontsize=10, color=P["muted"],
                wrap=True, transform=ax.transAxes)
        return
    keys = [k for k, _n, _u in bh.EVENT_SERIES if k in er.traces]
    axes = [fig.add_subplot(len(keys), 1, 1)]
    for i in range(1, len(keys)):
        axes.append(fig.add_subplot(len(keys), 1, i + 1, sharex=axes[0]))
    dur = float(np.median(er.durations)) if len(er.durations) else 0.0
    for ax, key in zip(axes, keys):
        name, unit = next((n, u) for k, n, u in bh.EVENT_SERIES if k == key)
        col = P["signal"] if key == "br" else P["threshold"]
        tr = np.atleast_2d(er.traces[key])
        valid = (er.table[f"{key}_valid"].to_numpy(bool) if f"{key}_valid" in er.table
                 else np.ones(len(tr), bool))
        for row, ok in zip(tr, valid):
            ax.plot(er.t_rel, row, lw=0.6, color=col if ok else P["muted"],
                    alpha=0.25 if ok else 0.15)
        med, mad = er.summary[key]
        ax.fill_between(er.t_rel, med - mad, med + mad, color=col, alpha=0.18, lw=0,
                        label="median ± MAD")
        n_ok = int(valid.sum())
        ax.plot(er.t_rel, med, lw=2.0, color=col,
                label=f"median of {n_ok} event{'s' if n_ok != 1 else ''}")
        ax.axvline(0.0, color=th.CHART["ORANGE_DARK"], lw=1.2)
        if dur > 0:
            ax.axvspan(0.0, dur, color=th.ORANGE, alpha=0.10, lw=0, zorder=0)
        t = er.tests.get(key) or {}
        for lo, hi, v in ((-er.pre_s, 0.0, t.get("median_pre")),
                          (0.0, er.post_s, t.get("median_post"))):
            if v is not None and np.isfinite(v):
                ax.hlines(v, lo, hi, colors=P["muted"], linestyles="--", lw=0.9)
        ax.set_ylabel(f"{name} ({unit})")
        ax.set_title(er.text(key), fontsize=9, loc="left", color=P["text"])
        _style(ax)
        _legend(ax)
    axes[-1].set_xlabel("Time from the event onset (s)  ·  dashed: the median before / after"
                        + ("  ·  shaded: the event's median duration" if dur > 0 else ""))
    for ax in axes[:-1]:
        ax.tick_params(labelbottom=False)
    axes[0].set_xlim(-er.pre_s, er.post_s)


def draw_phase(fig: Any, cp: "Optional[bh.Coupling]", message: str = "") -> None:
    """The heart rate over the breath cycle: its mean (± standard error) in
    each twelfth of the cycle, 0 % at the breath's burst, with the coupling
    score. *cp* None or too few cycles: *message* alone."""
    P = th.PLOT
    bins = np.asarray(getattr(cp, "phase_bins", np.array([])), dtype=float)
    if cp is None or not len(bins) or not np.isfinite(bins).any():
        ax = fig.add_subplot(111)
        ax.axis("off")
        ax.text(0.5, 0.5, message or
                f"Fewer than {bh.PLV_MIN_CYCLES} breath cycles with "
                f"{bh.PLV_MIN_BEATS} beats: nothing to show.",
                ha="center", va="center", fontsize=10, color=P["muted"], wrap=True,
                transform=ax.transAxes)
        return
    ax = fig.add_subplot(111)
    n = len(bins)
    centre = 100.0 * (np.arange(n) + 0.5) / n
    sem = np.asarray(cp.phase_sem, dtype=float)
    ax.axhline(0.0, color=P["muted"], lw=0.8)
    ax.fill_between(centre, bins - sem, bins + sem, color=P["signal"], alpha=0.20, lw=0,
                    label="mean ± standard error")
    ax.plot(centre, bins, "o-", color=P["signal"], lw=1.6, ms=4)
    if np.isfinite(cp.plv_phase_pct):
        ax.axvline(cp.plv_phase_pct, color=th.CHART["ORANGE_DARK"], lw=1.2,
                   label=f"HR peak, {cp.plv_phase_pct:.0f} % of the cycle")
    ax.set_xlim(0, 100)
    ax.set_xlabel("Position in the breath cycle (%)  ·  0 % = the breath's burst  ·  "
                  "coupling: 0 = unrelated, 1 = the same swing every breath")
    ax.set_ylabel("Heart rate − the cycle's mean (bpm)")
    ax.set_title(f"Coupling {cp.plv:.2f}  ·  swing {cp.plv_amp_bpm:.1f} bpm  ·  "
                 f"{cp.plv_cycles} breath cycles", fontsize=9, loc="left", color=P["text"])
    _style(ax)
    _legend(ax)


def _spearman(a: np.ndarray, b: np.ndarray) -> float:
    """Spearman's rho of *a* and *b*: Pearson's r of their ranks, ties
    averaged. A few wild swings (a cycle with a missed beat) then weigh no
    more than any other point."""
    def ranks(v: np.ndarray) -> np.ndarray:
        order = np.argsort(v, kind="mergesort")
        r = np.empty(len(v), dtype=float)
        r[order] = np.arange(len(v), dtype=float)
        # Ties share the mean of their ranks.
        sv = v[order]
        i = 0
        while i < len(sv):
            j = i
            while j + 1 < len(sv) and sv[j + 1] == sv[i]:
                j += 1
            if j > i:
                r[order[i:j + 1]] = np.mean(r[order[i:j + 1]])
            i = j + 1
        return r
    ra, rb = ranks(np.asarray(a, float)), ranks(np.asarray(b, float))
    if np.std(ra) == 0 or np.std(rb) == 0:
        return float("nan")
    return float(np.corrcoef(ra, rb)[0, 1])


def draw_swing_vs_rate(fig: Any, cp: "Optional[bh.Coupling]", message: str = "") -> None:
    """The heart rate's swing of each breath cycle against that cycle's own
    breathing rate, with the straight line through the points and the rank
    correlation.

    The swing follows the breathing rate by itself: slower breathing leaves
    the vagus longer to act, so the swing grows without the vagal drive
    changing at all. Two conditions breathing at different rates therefore
    cannot be compared on the swing alone, and this is the graph that shows
    whether that is what is happening. *cp* None or too few cycles:
    *message* alone.

    Spearman's rho, not Pearson's r: a cycle holding a missed or an extra
    beat gives a swing of hundreds of bpm, and a handful of those decide a
    Pearson r. The same few points would flatten the axis, so it is cut
    just above the bulk and the points left outside are counted in the
    title rather than dropped.
    """
    P = th.PLOT
    swing = np.asarray(getattr(cp, "per_cycle", np.array([])), dtype=float)
    rate = np.asarray(getattr(cp, "per_cycle_rate", np.array([])), dtype=float)
    ok = (np.isfinite(swing) & np.isfinite(rate) & (rate > 0)
          if len(swing) == len(rate) else np.zeros(0, dtype=bool))
    if cp is None or int(ok.sum()) < SWING_MIN_CYCLES:
        ax = fig.add_subplot(111)
        ax.axis("off")
        ax.text(0.5, 0.5, message or
                f"Fewer than {SWING_MIN_CYCLES} breath cycles measured: nothing to show.",
                ha="center", va="center", fontsize=10, color=P["muted"], wrap=True,
                transform=ax.transAxes)
        return
    swing, rate = swing[ok], rate[ok]
    ax = fig.add_subplot(111)
    ax.plot(rate, swing, "o", color=P["signal"], ms=3.5, alpha=0.45, mew=0)
    med = float(np.median(swing))
    rho = float("nan")
    if len(swing) > 2 and np.std(rate) > 0 and np.std(swing) > 0:
        rho = _spearman(rate, swing)
        slope, intercept = np.polyfit(rate, swing, 1)
        xs = np.array([rate.min(), rate.max()], dtype=float)
        ax.plot(xs, slope * xs + intercept, "-", color=th.CHART["ORANGE_DARK"], lw=1.6,
                label=f"least squares, {slope:+.2f} bpm per breath/min")
    ax.axhline(med, color=P["muted"], lw=1.0, ls="--", label=f"median swing {med:.1f} bpm")
    # The axis on the bulk: a few cycles with a missed or an extra beat
    # swing by hundreds of bpm and would leave the rest a flat line.
    top = max(float(np.percentile(swing, 99)) * 1.15, med * 3.0, med + 1.0)
    n_out = int(np.sum(swing > top))
    if n_out:
        ax.set_ylim(min(0.0, float(swing.min())), top)
    ax.set_xlabel("That cycle's breathing rate (/min)   ·   "
                  + ("the swing follows the breathing rate here: compare conditions at the "
                     "same rate" if np.isfinite(rho) and abs(rho) >= 0.3 else
                     "little dependence on the breathing rate"))
    ax.set_ylabel("HR swing in the cycle (bpm)")
    title = f"{len(swing)} breath cycles"
    if np.isfinite(rho):
        title = f"rho = {rho:+.2f}  ·  " + title
    if n_out:
        title += f"  ·  {n_out} above the axis (a missed or an extra beat)"
    ax.set_title(title, fontsize=9, loc="left", color=P["text"], pad=14)
    _style(ax)
    _legend(ax)


def draw_breathing(fig: Any, res: "resp.Breaths", x: np.ndarray, fs: float, t0: float,
                   view: float, rpeaks: "Optional[np.ndarray]" = None,
                   which: str = V_TRACE, review: "Sequence[dict]" = (),
                   current: "Optional[dict]" = None, ev: "Optional[dict]" = None,
                   edits: "Sequence[dict]" = (),
                   rate_span: "Optional[tuple[float, float]]" = None,
                   show_median: bool = True,
                   events_resp: "Optional[bh.EventResponse]" = None,
                   events_msg: str = "", width: float = VIEW_S,
                   coupling: "Optional[bh.Coupling]" = None,
                   coupling_msg: str = "") -> None:
    """The view *which* of the breaths (V_TRACE, V_RATE, V_DIST, V_PHASE,
    V_SWING or V_EVT); *width*: the seconds of trace shown."""
    if which == V_EVT:
        draw_around_events(fig, events_resp, events_msg)
        return
    if which == V_PHASE:
        draw_phase(fig, coupling, coupling_msg)
        return
    if which == V_SWING:
        draw_swing_vs_rate(fig, coupling, coupling_msg)
        return
    cands = resp.candidates(res)
    if which == V_RATE:
        draw_rate(fig, res, t0, view, rpeaks, fs, cands, review, ev, rate_span, show_median,
                  width)
    elif which == V_DIST:
        draw_distributions(fig, res, cands, review)
    else:
        draw_trace(fig, res, x, fs, t0, view, cands, review, current, ev, edits, width)


HOVER_TEXT = {"add": "click: add a breath here", "remove": "click: remove this breath",
              "exists": "a breath is already here · Shift+click: add one exactly here"}
HOVER_TEXT_EXACT = "Shift+click: add a breath exactly here"
PICK_PX = 8     # a click removes a breath within this many pixels of its dot


def _pick_s(event: Any) -> float:
    """How near a breath (s) a click at *event* removes it: PICK_PX on
    the axes clicked, at most resp.EDIT_MATCH_S (zoomed in, close breaths
    can be told apart)."""
    ax = getattr(event, "inaxes", None)
    try:
        lo, hi = ax.get_xlim()
        width = float(ax.bbox.width)
        if width > 0:
            return min(resp.EDIT_MATCH_S, PICK_PX * abs(hi - lo) / width)
    except Exception:
        pass
    return resp.EDIT_MATCH_S


def _shift(event: Any) -> bool:
    """Shift held during the mouse *event* (an exact addition)."""
    mods = getattr(event, "modifiers", None) or ()
    return ("shift" in {str(m).lower() for m in mods}
            or "shift" in str(getattr(event, "key", "") or "").lower())


def breath_hover_marker(fig: Any, res: "resp.Breaths", pv: dict, t0: float) -> list:
    """The edit preview on the trace (resp.edit_preview *pv*): a breath to
    add, green, at the top of the activity it snaps to, with its burst on
    the ECG; a breath to remove, crossed; a breath already there, grey.
    Artists that leave the limits alone (drawn over the trace's render)."""
    from matplotlib.lines import Line2D
    from matplotlib.patches import Rectangle
    axes = [a for a in fig.axes if a.get_label() != "<colorbar>"]
    if len(axes) < 2 or not len(res.env_t):
        return []
    ax1, ax2 = axes[0], axes[1]
    p = float(pv["t"])
    lo, hi = sorted(ax2.get_xlim())
    if not (lo <= t0 + p <= hi):
        return []
    op = pv["op"]
    col = {"add": th.GREEN, "remove": TEXT_DARK, "exists": th.PLOT["muted"]}[op]
    y = float(np.interp(p, res.env_t, res.smooth)) + float(np.median(res.envelope))
    out: list = []
    if op in ("add", "remove") and pv.get("t_off", p) > pv.get("t_on", p):
        on, off = t0 + float(pv["t_on"]), t0 + float(pv["t_off"])
        for ax in (ax1, ax2):
            out.append(ax.add_artist(Rectangle(
                (on, 0), off - on, 1, transform=ax.get_xaxis_transform(),
                fc=col, alpha=0.16 if op == "add" else 0.10, ec=col, lw=1.0,
                ls="-" if op == "add" else ":", zorder=3)))
    out.append(ax1.add_artist(Line2D([t0 + p] * 2, [0, 1], transform=ax1.get_xaxis_transform(),
                                     color=col, lw=1.2, ls="--", zorder=8)))
    out.append(ax2.add_artist(Line2D(
        [t0 + p], [y], ls="none", zorder=11, color=col,
        **(dict(marker="x", ms=11, mew=2.4) if op == "remove" else
           dict(marker="o", ms=10, mfc="none", mew=2.0)))))
    text = HOVER_TEXT_EXACT if op == "add" and pv.get("exact") else HOVER_TEXT[op]
    out.append(ax2.annotate(text, xy=(t0 + p, y), xytext=(0, 12),
                            textcoords="offset points", ha="center", va="bottom",
                            fontsize=8, fontweight="bold", color=col, zorder=12,
                            annotation_clip=False,
                            bbox=dict(boxstyle="round,pad=0.2", fc=th.PLOT["axes"], ec=col,
                                      alpha=0.9, lw=0.8)))
    return out


def noise_hover_marker(fig: Any, pv: dict, t0: float) -> list:
    """Annotate Noise, under the mouse: the stretch being dragged (grey,
    hatched), the noise stretch a click would remove, or where a drag
    starts."""
    from matplotlib.lines import Line2D
    from matplotlib.patches import Rectangle
    axes = list(fig.axes)
    if len(axes) < 2:
        return []
    ax1, ax2 = axes[0], axes[1]
    out: list = []
    op = pv["op"]
    if op in ("noise", "unnoise"):
        a, b = t0 + float(pv["t_on"]), t0 + float(pv["t_off"])
        for ax in (ax1, ax2):
            out.append(ax.add_artist(Rectangle(
                (a, 0), max(b - a, 1e-6), 1, transform=ax.get_xaxis_transform(),
                fc=NOISE_COL, alpha=0.28 if op == "noise" else 0.10, ec=TEXT_DARK,
                lw=1.2, ls="-" if op == "noise" else "--", hatch="xx", zorder=3)))
        x_txt = (a + b) / 2
        text = (f"noise {b - a:.2f} s" if op == "noise"
                else "click: remove this noise stretch")
    else:
        x_txt = t0 + float(pv["t"])
        for ax in (ax1, ax2):
            out.append(ax.add_artist(Line2D([x_txt] * 2, [0, 1],
                                            transform=ax.get_xaxis_transform(),
                                            color=NOISE_COL, lw=1.0, ls="--", zorder=8)))
        text = "drag: mark noise"
    out.append(ax1.annotate(text, xy=(x_txt, 1.0), xycoords=ax1.get_xaxis_transform(),
                            xytext=(0, -14), textcoords="offset points", ha="center",
                            va="top", fontsize=8, fontweight="bold", color=TEXT_DARK,
                            zorder=12, annotation_clip=False,
                            bbox=dict(boxstyle="round,pad=0.2", fc=th.PLOT["axes"],
                                      ec=NOISE_COL, alpha=0.9, lw=0.8)))
    return out


class BreathingTabMixin:
    """ECGApp Breathing tab."""

    def _build_tab_breathing(self: ECGApp) -> None:
        """Built the first time the tab is opened (nothing else reads its
        widgets; _refresh_breathing_tab waits for them)."""
        lazy = getattr(self, "_lazy_tabs", None)
        if lazy is not None and self.tabs.get() != TAB_BREATHING:
            lazy[TAB_BREATHING] = self._build_tab_breathing_now
            return
        self._build_tab_breathing_now()

    def _build_tab_breathing_now(self: ECGApp) -> None:
        page = self.tabs.tab(TAB_BREATHING)
        page.grid_rowconfigure(2, weight=1)
        page.grid_columnconfigure(0, weight=1)
        self._br_view = 0.0
        self._br_busy = False
        self._br_which = V_TRACE
        self._br_cand_i = 0
        self._br_edit = False              # Annotate: Breath
        self._br_noise = False             # Annotate: Noise
        self._br_drag: "Optional[float]" = None     # a Noise drag's start (s)
        small = dict(height=26, font=FONT_SMALL)

        # one line: the settings, the actions, ? and the status
        top = ctk.CTkFrame(page, **card_style())
        top.grid(row=0, column=0, sticky="ew", padx=PAGE_PAD_X, pady=(PAGE_PAD_Y, SPACE_S))
        bar = ctk.CTkFrame(top, fg_color="transparent")
        bar.pack(fill="x", padx=SPACE_S, pady=SPACE_S)
        # The detector's settings (set by Auto-tune, rarely typed): in a
        # Settings panel like the Filters one, not in the tab's top line.
        self.br_settings = Popover(page.winfo_toplevel(), title="Breath detection settings")
        sb = self.br_settings.body
        self._br_ent: "dict[str, ctk.CTkEntry]" = {}
        rows = (("lo", "EMG band, low (Hz)", resp.EMG_BAND_HZ[0],
                 "The breathing muscles' activity is read in this band of the ECG."),
                ("hi", "EMG band, high (Hz)", resp.EMG_BAND_HZ[1], ""),
                ("pre", "QRS blanked before R (ms)", resp.QRS_BLANK_MS[0],
                 "The part of each beat left out around its R peak."),
                ("post", "QRS blanked after R (ms)", resp.QRS_BLANK_MS[1], ""),
                ("k", "Threshold k", 0.5,
                 "A burst counts as a breath above k × its local spread."))
        for r, (key, label, val, hint) in enumerate(rows):
            ctk.CTkLabel(sb, text=label, font=FONT_SMALL, text_color=TEXT, anchor="w"
                         ).grid(row=2 * r, column=0, sticky="w", pady=(SPACE_XS, 0))
            e = ctk.CTkEntry(sb, width=70, **input_style(**small))
            e.insert(0, f"{val:g}")
            e.grid(row=2 * r, column=1, sticky="e", padx=(SPACE_M, 0), pady=(SPACE_XS, 0))
            e.bind("<Return>", lambda _e: self._run_breathing())
            if hint:
                ctk.CTkLabel(sb, text=hint, font=FONT_HINT, text_color=MUTED, anchor="w",
                             wraplength=300, justify="left"
                             ).grid(row=2 * r + 1, column=0, columnspan=2, sticky="w")
            self._br_ent[key] = e
        # the average beat taken off (the blanking then only ±a few ms); an
        # older session found without it keeps the blanking
        self._br_subtract = ctk.BooleanVar(value=True)
        self.chk_br_subtract = ctk.CTkCheckBox(
            sb, text="Subtract the average beat first", variable=self._br_subtract,
            font=FONT_SMALL, checkbox_width=16, checkbox_height=16, width=0)
        self.chk_br_subtract.grid(row=2 * len(rows), column=0, columnspan=2, sticky="w",
                                  pady=(SPACE_S, 0))
        ctk.CTkLabel(sb, text="Auto-tune sets them for the recording; Find breaths uses "
                              "them as typed.", font=FONT_HINT, text_color=MUTED,
                     anchor="w", wraplength=300, justify="left"
                     ).grid(row=2 * len(rows) + 1, column=0, columnspan=2, sticky="w",
                            pady=(SPACE_S, 0))
        self.btn_br_settings = ctk.CTkButton(
            bar, text="Settings ▾", width=0,
            command=lambda: self.br_settings.toggle(self.btn_br_settings),
            **button_style("secondary", **small))
        self.btn_br_settings.pack(side="left", padx=(0, 8))
        self.btn_br_tune = ctk.CTkButton(bar, text="Auto-tune", width=0,
                                         command=lambda: self._run_breathing(tune=True),
                                         **button_style("primary", **small))
        self.btn_br_tune.pack(side="left", padx=(2, 4))
        self.btn_br_run = ctk.CTkButton(bar, text="Find breaths", width=0,
                                        command=self._run_breathing,
                                        **button_style("secondary", **small))
        self.btn_br_run.pack(side="left", padx=(0, 4))
        self._add_compute_state(
            self.btn_br_run,
            lambda: COMPUTING if getattr(self, "_br_busy", False) else self._breathing_state())
        self.btn_br_csv = ctk.CTkButton(bar, text="CSV…", width=0, state="disabled",
                                        command=self._export_breathing_csv,
                                        **button_style("accent", **small))
        self.btn_br_csv.pack(side="left", padx=(0, 4))
        self.btn_br_help = ctk.CTkButton(bar, text="?", width=26,
                                         command=self._toggle_breathing_help,
                                         **button_style("secondary", **small))
        self.btn_br_help.pack(side="left")
        self.lbl_br_status = ctk.CTkLabel(bar, text="", font=FONT_HINT, text_color=MUTED,
                                          anchor="e", justify="right")
        self.lbl_br_status.pack(side="right", padx=(8, 0))
        self.br_help = Popover(page.winfo_toplevel(), title="Breathing")
        ctk.CTkLabel(self.br_help.body, text=HELP, font=FONT_HINT, text_color=TEXT, anchor="w",
                     justify="left", wraplength=520).pack(fill="x")
        self.lbl_br_tune = ctk.CTkLabel(self.br_help.body, text="", font=FONT_HINT,
                                        text_color=MUTED, anchor="w", justify="left",
                                        wraplength=520)
        self.lbl_br_tune.pack(fill="x", pady=(SPACE_S, 0))

        # compact tiles; To review: the flagged events left to look at
        # The stat cells of Signal quality: grey cells in a white card, the
        # same label / value / note fonts.
        tiles_card = ctk.CTkFrame(page, **card_style())
        tiles_card.grid(row=1, column=0, sticky="ew", padx=PAGE_PAD_X, pady=(0, SPACE_S))
        tiles = ctk.CTkFrame(tiles_card, fg_color="transparent")
        tiles.pack(fill="x", padx=SPACE_S, pady=SPACE_S)
        self._br_tiles: "dict[str, Any]" = {}
        for i, (key, label, unit, _f) in enumerate(_TILES):
            wide = key == "review"
            tiles.grid_columnconfigure(i, weight=3 if wide else 2, uniform=None)
            tile = ctk.CTkFrame(tiles, **cell_style())
            tile.grid(row=0, column=i, sticky="nsew", padx=(0 if i == 0 else 6, 0))
            ctk.CTkLabel(tile, text=label, font=FONT_KPI_LABEL, text_color=MUTED, anchor="w",
                         height=14).grid(row=0, column=0, columnspan=2, sticky="w",
                                         padx=10, pady=(6, 0))
            tile.value_label = ctk.CTkLabel(tile, text="—", font=FONT_KPI_VALUE,
                                            text_color=TEXT, anchor="w", height=22)
            tile.value_label.grid(row=1, column=0, sticky="w", padx=(10, 4), pady=(0, 6))
            tile.note_label = ctk.CTkLabel(tile, text=unit, font=FONT_HINT, text_color=MUTED,
                                           anchor="w", justify="left", height=22)
            tile.note_label.grid(row=1, column=1, sticky="w", padx=(0, 10), pady=(0, 6))
            if wide:
                for w in (tile, *tile.winfo_children()):
                    w.bind("<Button-1>", lambda _e: self._breathing_goto_todo())
                    try:
                        w.configure(cursor="hand2")
                    except (ValueError, tk.TclError):
                        pass
            self._br_tiles[key] = tile

        plot = ctk.CTkFrame(page, **card_style())
        plot.grid(row=2, column=0, sticky="nsew", padx=PAGE_PAD_X, pady=(0, PAGE_PAD_Y))
        nav = ctk.CTkFrame(plot, fg_color="transparent")
        nav.pack(fill="x", padx=SPACE_S, pady=(SPACE_S, 0))
        self.br_views = PillGroup(nav, VIEWS, command=self._breathing_show, compact=True)
        self.br_views.set(V_TRACE)
        self.br_views.pack(side="left", padx=(0, 12))
        self._br_nav = ctk.CTkFrame(nav, fg_color="transparent")
        self._br_nav.pack(side="left")
        for text, d in (("◀◀", -6.0), ("◀", -1.0), ("▶", 1.0), ("▶▶", 6.0)):
            ctk.CTkButton(self._br_nav, text=text, width=34, command=lambda d=d: self._breathing_step(d),
                          **button_style("secondary", **small)).pack(side="left", padx=(0, 4))
        # the seconds of trace shown (the wheel on the trace zooms too)
        self.br_view_zoom = PillGroup(self._br_nav, [n for n, _s in VIEW_SPANS],
                                      command=self._breathing_view_zoom, compact=True)
        self.br_view_zoom.set(next(n for n, w in VIEW_SPANS if w == self._breathing_width()))
        self.br_view_zoom.pack(side="left", padx=(6, 4))
        # Rate over time: the span shown, stepping, the median line
        self._br_rate_span: "Optional[float]" = None
        self._br_rate_lo = 0.0
        self._br_rate_nav = ctk.CTkFrame(nav, fg_color="transparent")
        self.br_rate_zoom = PillGroup(self._br_rate_nav, [n for n, _s in RATE_SPANS],
                                      command=self._breathing_rate_zoom, compact=True)
        self.br_rate_zoom.set("All")
        self.br_rate_zoom.pack(side="left", padx=(0, 6))
        self._br_rate_steps = []
        for text, d in (("◀", -0.5), ("▶", 0.5)):
            b = ctk.CTkButton(self._br_rate_nav, text=text, width=30,
                              command=lambda d=d: self._breathing_rate_step(d),
                              **button_style("secondary", **small))
            b.pack(side="left", padx=(0, 4))
            self._br_rate_steps.append(b)
        self.chk_br_median = ctk.CTkCheckBox(
            self._br_rate_nav, text="Median", font=FONT_SMALL, text_color=MUTED,
            fg_color=BLUE, checkmark_color="white", border_color=BORDER2, width=16,
            checkbox_width=18, checkbox_height=18, corner_radius=4, border_width=2,
            command=self._draw_breathing)
        self.chk_br_median.select()
        self.chk_br_median.pack(side="left", padx=(8, 0))
        # Around events: which annotations, the windows, the table to a CSV
        self._br_evt_nav = ctk.CTkFrame(nav, fg_color="transparent")
        ctk.CTkLabel(self._br_evt_nav, text="Events", font=FONT_HINT, text_color=MUTED
                     ).pack(side="left", padx=(0, 4))
        self.cb_br_evt = ctk.CTkComboBox(self._br_evt_nav, width=170, values=["All"],
                                         state="readonly",
                                         command=lambda _v: self._draw_breathing(),
                                         **combo_style(height=26))
        self.cb_br_evt.set("All")
        self.cb_br_evt.pack(side="left", padx=(0, 8))
        self._br_evt_ent: "dict[str, ctk.CTkEntry]" = {}
        for key, label, val in (("pre", "Before (s)", EVT_PRE_S), ("post", "After (s)", EVT_POST_S)):
            ctk.CTkLabel(self._br_evt_nav, text=label, font=FONT_HINT, text_color=MUTED
                         ).pack(side="left", padx=(0, 3))
            e = ctk.CTkEntry(self._br_evt_nav, width=44, **input_style(**small))
            e.insert(0, f"{val:g}")
            e.pack(side="left", padx=(0, 8))
            e.bind("<Return>", lambda _e: self._draw_breathing())
            self._br_evt_ent[key] = e
        self.btn_br_evt_csv = ctk.CTkButton(self._br_evt_nav, text="Events CSV…", width=0,
                                            command=self._export_breathing_events_csv,
                                            **button_style("accent", **small))
        self.btn_br_evt_csv.pack(side="left")
        # Editing the breaths: on, a click on the trace adds or removes one
        self._br_nav_end = ctk.CTkFrame(nav, fg_color="transparent", width=1, height=1)
        self._br_nav_end.pack(side="left")
        # a second line: where the view is, and the annotation tools
        row2 = ctk.CTkFrame(plot, fg_color="transparent")
        row2.pack(fill="x", padx=SPACE_S, pady=(4, 0))
        # Annotate: a click adds / removes a breath, a drag marks noise
        self.br_annotate = PillGroup(row2, list(ANNOTATE), command=self._set_breathing_annotate,
                                     compact=True)
        self.br_annotate.set("Off")
        self.br_annotate.pack(side="right")
        ctk.CTkLabel(row2, text="Annotate", font=FONT_HINT, text_color=MUTED
                     ).pack(side="right", padx=(8, 4))
        self.btn_br_edit_undo = ctk.CTkButton(row2, text="Undo", width=0,
                                              command=self._undo_breathing_edit,
                                              **button_style("link", **small))
        self.lbl_br_edits = ctk.CTkLabel(row2, text="", font=FONT_HINT, text_color=MUTED)
        self.lbl_br_edits.pack(side="right", padx=(0, 6))
        self.lbl_br_view = ctk.CTkLabel(row2, text="", font=FONT_HINT, text_color=MUTED)
        self.lbl_br_view.pack(side="left", padx=(2, 0))

        # Doubts bar: where the rules see something odd, one at a time (to
        # look at; settled by annotating: a breath added, a noise stretch)
        self._br_check = ctk.CTkFrame(plot, fg_color=BG, corner_radius=8)
        chk = self._br_check
        ctk.CTkLabel(chk, text="DOUBTS", font=FONT_BADGE, text_color=MUTED
                     ).pack(side="left", padx=(10, 8), pady=4)
        ctk.CTkButton(chk, text="◀", width=30, command=lambda: self._breathing_goto(-1),
                      **button_style("secondary", **small)).pack(side="left", padx=(0, 4))
        ctk.CTkButton(chk, text="▶", width=30, command=lambda: self._breathing_goto(1),
                      **button_style("secondary", **small)).pack(side="left", padx=(0, 8))
        self.lbl_br_cand = ctk.CTkLabel(chk, text="", font=FONT_SMALL, text_color=TEXT,
                                        anchor="w")
        self.lbl_br_cand.pack(side="left", padx=(0, 10))
        # a long interval with a weak bump in its middle: add it as a breath
        self.btn_br_maybe = ctk.CTkButton(chk, text="Add the possible breath", width=0,
                                          command=self._breathing_add_maybe,
                                          **button_style("secondary", **small))
        self.lbl_br_left = ctk.CTkLabel(chk, text="", font=FONT_HINT, text_color=MUTED)
        self.lbl_br_left.pack(side="right", padx=10)

        holder = ctk.CTkFrame(plot, fg_color="transparent")
        holder.pack(fill="both", expand=True, padx=SPACE_S, pady=SPACE_S)
        self._br_holder = holder
        self._slots["breathing"] = CanvasSlot(holder, 12, 6.5, toolbar=True,
                                              placeholder="Open the tab after Detect Peaks")
        try:
            self._slots["breathing"].canvas.mpl_connect("button_press_event",
                                                        self._breathing_click)
            self._slots["breathing"].canvas.mpl_connect("scroll_event",
                                                        self._breathing_scroll)
            self._slots["breathing"].canvas.mpl_connect("motion_notify_event",
                                                        self._breathing_hover)
            self._slots["breathing"].canvas.mpl_connect("button_release_event",
                                                        self._breathing_release)
            self._slots["breathing"].canvas.mpl_connect("figure_leave_event",
                                                        lambda _e: self._breathing_unhover())
        except Exception as exc:
            log.debug("breathing click: %s", exc)
        self._refresh_breathing_tab()

    def _toggle_breathing_help(self: ECGApp) -> None:
        self.br_help.toggle(self.btn_br_help)

    # ── state ─────────────────────────────────────────────────────

    def _breathing_current(self: ECGApp) -> "Optional[resp.Breaths]":
        return getattr(self.analysis, "breathing", None)

    def _breathing_review(self: ECGApp) -> "list[dict]":
        """What leaves breaths out of the analysis: the noise stretches (and
        an older session's decisions not turned into noise yet)."""
        return resp.exclusions(self.analysis)

    def _breathing_settle_legacy(self: ECGApp) -> None:
        """An older session's decisions on the flagged events: the excluded
        ones become noise stretches (the same breaths and intervals out),
        the others are dropped (every breath is in the analysis now)."""
        review = getattr(self.analysis, "breathing_review", None)
        res = self._breathing_current()
        if not review or res is None:
            return
        self._breathing_edits().extend(resp.legacy_noise(res, review))
        self.analysis.breathing_review = []

    def _breathing_state(self: ECGApp) -> str:
        res = self._breathing_current()
        if res is None:
            return NOT_COMPUTED
        rp = self.detection.rpeaks_ok
        return (UP_TO_DATE if self.analysis.breathing_basis == resp.peaks_basis(rp)
                else OUT_OF_DATE)

    def _breathing_on_open(self: ECGApp) -> None:
        """Opening the tab finds the breaths (auto-tuned) when there are beats
        and no breaths yet."""
        rp = self.detection.rpeaks_ok
        if (self._breathing_current() is None and rp is not None and len(rp)
                and not getattr(self, "_br_busy", False)):
            saved = getattr(self.analysis, "breathing_settings", None)
            if saved:                    # from the session: the same settings
                for key, val in (("lo", saved["band"][0]), ("hi", saved["band"][1]),
                                 ("pre", saved["blank_ms"][0]),
                                 ("post", saved["blank_ms"][1]), ("k", saved["k"])):
                    self._br_ent[key].delete(0, "end")
                    self._br_ent[key].insert(0, f"{float(val):g}")
                self._br_subtract.set(bool(saved.get("subtract", False)))
                self._run_breathing(tune=False, restored=bool(saved.get("tuned")))
            else:
                self._run_breathing(tune=True)
        else:
            # Opening the tab: the figure is drawn again only if what it
            # shows changed while the tab was away.
            self._refresh_breathing_tab(reuse=True)

    def _breathing_coupling(self: ECGApp, res: "Optional[resp.Breaths]",
                            review: "Sequence[dict]", later: bool
                            ) -> "tuple[Optional[bh.Coupling], bool]":
        """(the heart-breathing coupling of *res*, whether it is known now).
        Kept for the breaths, decisions and peaks it was computed on; *later*:
        not computed here when it is not kept but a moment after (an edit
        or a decision then does not wait for it: a long recording takes a
        good part of a second), the tile filled when it is."""
        rp = self.detection.rpeaks_ok
        if res is None or rp is None:
            return None, True
        opts = rr_options(self)
        key = (tuple((d.get("kind"), d.get("t"), d.get("ok")) for d in review),
               resp.peaks_basis(rp), *rr_options_key(opts))
        hit = getattr(self, "_br_cp_cache", None)
        if hit is not None and hit[0] is res and hit[1] == key:
            return hit[2], True
        if later:
            if getattr(self, "_br_cp_after", None) is not None:
                try:
                    self.after_cancel(self._br_cp_after)
                except (tk.TclError, ValueError):
                    log.debug("coupling job already gone", exc_info=True)
            self._br_cp_after = self.after(250, self._breathing_coupling_now)
            return None, False
        try:
            cp = bh.coupling(res, rp, float(self.signal.fs), review, **opts)
        except Exception as exc:          # never stops the tab
            log.debug("breathing coupling: %s", exc)
            cp = None
        self._br_cp_cache = (res, key, cp)
        return cp, True

    def _breathing_coupling_now(self: ECGApp) -> None:
        self._br_cp_after = None
        if not hasattr(self, "_br_tiles"):
            return
        res = self._breathing_current()
        cp, _known = self._breathing_coupling(res, list(self._breathing_review()), later=False)
        self._show_breathing_coupling(cp)

    def _show_breathing_coupling(self: ECGApp, cp: "Optional[Any]") -> None:
        for key, _l, unit, fmt in _TILES:
            if key not in _COUPLING_TILES:
                continue
            tile = self._br_tiles[key]
            if key == "br_hf_ms2":
                v = cp.hf_ms2 if cp is not None else float("nan")
                tile.value_label.configure(text=fmt.format(v) if np.isfinite(v) else "—",
                                           text_color=TEXT)
                peak = cp.hf_ratio if cp is not None else float("nan")
                # Windows dropped because the breathing is past half the
                # heart rate were silent until now: the value simply went
                # missing, with nothing said about why.
                n_alias = int(getattr(cp, "hf_aliased", 0) or 0) if cp is not None else 0
                tile.note_label.configure(
                    text=unit
                    + (f"\npeak ×{peak:.1f} the bands beside" if np.isfinite(peak) else "")
                    + (f"\n{n_alias} × {bh.HF_WIN_S:.0f} s left out: breathing past half the "
                       "heart rate" if n_alias else ""))
                continue
            if key == "rsa_plv":
                v = cp.plv if cp is not None else float("nan")
                tile.value_label.configure(text=fmt.format(v) if np.isfinite(v) else "—",
                                           text_color=TEXT)
                amp = cp.plv_amp_bpm if cp is not None else float("nan")
                where = (f" at {cp.plv_phase_pct:.0f} % of the cycle"
                         if cp is not None and np.isfinite(cp.plv_phase_pct) else "")
                tile.note_label.configure(
                    text="0 = unrelated, 1 = the same swing every breath"
                    + (f"\n{amp:.1f} bpm{where} ({cp.plv_cycles} cycles)"
                       if cp is not None and np.isfinite(amp)
                       else f"\nunder {bh.PLV_MIN_CYCLES} breath cycles measured"))
                continue
            v = cp.rsa_bpm if cp is not None else float("nan")
            tile.value_label.configure(text=fmt.format(v) if np.isfinite(v) else "—",
                                       text_color=TEXT)
            lag = cp.lag_s if cp is not None else float("nan")
            tile.note_label.configure(
                text=unit + (f"\nHR lags {lag:+.0f} s (r {cp.lag_r:.2f})"
                             if cp is not None and np.isfinite(lag) else ""))

    def _refresh_breathing_tab(self: ECGApp, quick: bool = False,
                               reuse: bool = False) -> None:
        """The tiles, the review bar and the figure. *quick* (after an edit
        or a decision): the coupling tile follows a moment later. *reuse*:
        the figure is kept when it already shows the same (see _draw_breathing)."""
        if not hasattr(self, "lbl_br_status"):
            return
        state = self._breathing_state()
        try:
            self.tabs.set_state(TAB_BREATHING, state,
                                ("found on earlier peaks: Find breaths again",)
                                if state == OUT_OF_DATE else ())
        except Exception as exc:
            log.debug("breathing tab state: %s", exc)
        if state != OUT_OF_DATE:
            self._breathing_settle_legacy()
        res = self._breathing_current()
        review = self._breathing_review()
        met = resp.breath_metrics(res, review=review)
        cands = resp.candidates(res)
        spans = resp.noise_spans(review)
        noisy = [resp.in_noise(c, spans) for c in cands]
        n_todo = sum(not x for x in noisy)
        n_noise = len(cands) - n_todo
        met["review"] = float(n_todo) if res is not None else float("nan")
        cp, cp_known = self._breathing_coupling(res, review, later=quick)
        for key, _l, unit, fmt in _TILES:
            if key in _COUPLING_TILES:
                if cp_known:
                    if key == "rsa_bpm":        # fills every coupling tile
                        self._show_breathing_coupling(cp)
                else:                       # being computed: the last value, dimmed
                    self._br_tiles[key].value_label.configure(text_color=MUTED)
                continue
            v = met.get(key, float("nan"))
            tile = self._br_tiles[key]
            tile.value_label.configure(text=fmt.format(v) if np.isfinite(v) else "—")
            if key == "review":
                head = (f"of {len(cands)} flagged · {n_noise} in noise" if cands
                        else "nothing flagged")
                tile.note_label.configure(text=head + "\n" + LONG_RULE + " · " + LARGE_RULE,
                                          text_color=MUTED)
                tile.value_label.configure(text_color=ORANGE if n_todo else TEXT)
        tu = getattr(self.analysis, "breathing_tuning", None)
        st = getattr(self.analysis, "breathing_settings", None) or {}
        from_session = tu is None and st.get("tuned")
        self.lbl_br_tune.configure(text=("Auto-tuned for this recording: " + tu.text())
                                   if tu is not None else
                                   "Auto-tuned settings, from the saved session."
                                   if from_session else "Settings as typed (no auto-tune).")
        self.btn_br_csv.configure(state="normal" if res is not None and res.n else "disabled")
        self._update_breathing_check(cands, review)
        self._update_breathing_edit_bar()
        if res is None:
            if not getattr(self, "_br_busy", False):
                self.lbl_br_status.configure(text="", text_color=MUTED)
            self._slots["breathing"].update(lambda fig: None)
            self.lbl_br_view.configure(text="")
            return
        stale = state == OUT_OF_DATE
        self.lbl_br_status.configure(
            text=(f"rhythm {res.dominant_hz:.2f} Hz · "
                  + ("auto-tuned" if tu is not None or from_session else "settings as typed")
                  + (f"  ·  {len(mv)} stretch{'es' if len(mv) > 1 else ''} of movement "
                     f"left out ({sum(b - a for a, b in mv):.1f} s: mark as noise to "
                     "check)" if (mv := getattr(res, "movement", None)) else "")
                  + ("  ·  ⚠ found on earlier peaks: Find breaths again" if stale else "")
                  if res.n else "; ".join(res.notes) or "No breath found."),
            text_color=ORANGE if stale or not res.n else MUTED)
        self._draw_breathing(reuse=reuse)

    # ── the views ─────────────────────────────────────────────────

    def _breathing_show(self: ECGApp, which: str) -> None:
        self._br_which = which
        if self.br_views.get() != which:
            self.br_views.set(which)
        self._draw_breathing()

    def _draw_breathing(self: ECGApp, reuse: bool = False) -> None:
        """Draw the view. *reuse* (the tab opened): not drawn again when the
        figure already shows the same thing, the whole figure was otherwise
        laid out and rendered again at each visit of the tab."""
        res = self._breathing_current()
        x = self.signal.raw
        if res is None or x is None:
            return
        fs = float(self.signal.fs)
        t = self.signal.time
        t0 = float(t[0]) if t is not None and len(t) else 0.0
        dur = len(x) / fs
        width = self._breathing_width()
        self._br_view = float(np.clip(self._br_view, 0.0, max(0.0, dur - width)))
        view = self._br_view
        which = getattr(self, "_br_which", V_TRACE)
        if which == V_RATE:
            self._br_rate_nav.pack(side="left", before=self._br_nav_end)
        else:
            self._br_rate_nav.pack_forget()
        cp_view, cp_msg = None, ""
        if which in (V_PHASE, V_SWING):
            if self.detection.rpeaks_ok is None or not len(self.detection.rpeaks_ok):
                cp_msg = "Detect the beats first: the heart rate is read between them."
            elif self._breathing_state() == OUT_OF_DATE:
                cp_msg = ("The breaths were found on earlier peaks: Find breaths again.")
            else:
                cp_view, _known = self._breathing_coupling(res, list(self._breathing_review()),
                                                           later=False)
        er, er_msg = None, ""
        if which == V_EVT:
            self._br_evt_nav.pack(side="left", before=self._br_nav_end)
            er, er_msg = self._breathing_events_response()
        else:
            self._br_evt_nav.pack_forget()
        rate_span = self._breathing_rate_window(dur)
        show_median = bool(self.chk_br_median.get()) if hasattr(self, "chk_br_median") else True
        if which == V_TRACE:
            self._br_nav.pack(side="left", before=self._br_nav_end)
            self.lbl_br_view.configure(
                text=f"{t0 + view:.1f}–{t0 + min(dur, view + width):.1f} s of "
                     f"{t0:.0f}–{t0 + dur:.0f} s  (◀ ▶ one window, ◀◀ ▶▶ six; "
                     "wheel to zoom)")
        else:
            self._br_nav.pack_forget()
            self.lbl_br_view.configure(
                text=(f"{t0 + rate_span[0]:.0f}–{t0 + rate_span[1]:.0f} s · " if rate_span
                      else "") + "wheel to zoom, click a time to see the trace there"
                if which == V_RATE else
                "onset: each annotation's start" if which == V_EVT else
                "every breath cycle stretched to the same length, then averaged"
                if which == V_PHASE else
                "one point per breath cycle: its swing against its own rate"
                if which == V_SWING else
                "the two rules, drawn: the red and orange lines are the thresholds")
        rp = self.detection.rpeaks_ok
        review = list(self._breathing_review())
        cur = self._breathing_cand()
        ev = _events(self)
        edits = list(self._breathing_edits())
        slot = self._slots["breathing"]
        key = _figure_key(res, x, fs, t0, view, rp, which, review, cur, ev, edits,
                          rate_span, show_median, er, er_msg, width, th.PLOT,
                          cp_view, cp_msg)
        last = getattr(self, "_br_drawn", None)
        if (reuse and last is not None and last[0] is slot
                and slot._draw_fn is last[1] and last[2] == key):
            return
        fn = (lambda fig: draw_breathing(fig, res, np.asarray(x), fs, t0, view, rp, which,
                                         review, cur, ev, edits, rate_span, show_median,
                                         er, er_msg, width, cp_view, cp_msg))
        self._br_drawn = (slot, fn, key)
        slot.update(fn)

    # ── Around events ─────────────────────────────────────────────

    def _breathing_events_response(self: ECGApp
                                   ) -> "tuple[Optional[bh.EventResponse], str]":
        """(the rates around the events chosen, or None and why not). The
        label choices follow the annotations."""
        from ecg.ui.event_locked_view import annotation_label_options
        anns = list(getattr(self.analysis, "annotations", None) or ())
        opts = annotation_label_options(anns)
        if list(self.cb_br_evt.cget("values")) != opts:
            self.cb_br_evt.configure(values=opts)
            if self.cb_br_evt.get() not in opts:
                self.cb_br_evt.set(opts[0])
        res = self._breathing_current()
        if res is None:
            return None, "Find the breaths first."
        if not anns:
            return None, ("No annotation: mark each event (a stimulation, an injection) "
                          "with an annotation; its start is the onset.")
        try:
            pre = float(self._br_evt_ent["pre"].get())
            post = float(self._br_evt_ent["post"].get())
            if pre <= 0 or post <= 0:
                raise ValueError
        except ValueError:
            return None, "Before and After must be numbers of seconds above 0."
        t = self.signal.time
        t0 = float(t[0]) if t is not None and len(t) else 0.0
        events, others, durs = events_in_trace(anns, self.cb_br_evt.get(), t0)
        if not events:
            return None, "No annotation with this label."
        try:
            er = bh.around_events(res, events, self._breathing_review(),
                                  self.detection.rpeaks_ok, float(self.signal.fs), pre, post,
                                  other_onsets=others, durations=durs)
        except ValueError as exc:
            return None, str(exc)
        self._br_evt_last = (er, t0)
        return er, ""

    def _export_breathing_events_csv(self: ECGApp, path: "Optional[str]" = None) -> int:
        """The per-event table of Around events to a CSV; returns the rows."""
        er, msg = self._breathing_events_response()
        if er is None:
            self.lbl_br_view.configure(text=msg)
            return 0
        if path is None:
            from tkinter import filedialog
            path = filedialog.asksaveasfilename(parent=self, defaultextension=".csv",
                                                filetypes=[("CSV", "*.csv")],
                                                initialfile="breathing_events.csv")
            if not path:
                return 0
        t = self.signal.time
        t0 = float(t[0]) if t is not None and len(t) else 0.0
        rows = bh.event_rows(er, t0)
        with open(path, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        return len(rows)

    # ── Rate over time: zoom ──────────────────────────────────────

    def _breathing_rate_window(self: ECGApp, dur: float
                               ) -> "Optional[tuple[float, float]]":
        """(start, end) of the rate shown, in s from the start, kept within
        the recording; None: all of it."""
        span = getattr(self, "_br_rate_span", None)
        if span is None or span >= dur:
            self._br_rate_span = None
            for b in getattr(self, "_br_rate_steps", ()):
                b.configure(state="disabled")
            return None
        for b in getattr(self, "_br_rate_steps", ()):
            b.configure(state="normal")
        lo = float(np.clip(getattr(self, "_br_rate_lo", 0.0), 0.0, dur - span))
        self._br_rate_lo = lo
        return lo, lo + span

    def _breathing_rate_zoom(self: ECGApp, name: str) -> None:
        """A span from the pills, centred on the middle of what is shown."""
        span = dict(RATE_SPANS).get(name)
        old = getattr(self, "_br_rate_span", None)
        x = self.signal.raw
        dur = len(x) / float(self.signal.fs) if x is not None else 0.0
        # from the whole recording: around the trace last looked at
        mid = self._br_rate_lo + old / 2 if old else min(dur, self._br_view + self._breathing_width() / 2)
        self._br_rate_span = span
        if span:
            self._br_rate_lo = mid - span / 2
        self._draw_breathing()

    def _breathing_rate_step(self: ECGApp, d: float) -> None:
        """Move the rate shown by *d* spans."""
        span = getattr(self, "_br_rate_span", None)
        if span:
            self._br_rate_lo += d * span
            self._draw_breathing()

    def _breathing_width(self: ECGApp) -> float:
        """The seconds of trace shown."""
        return float(getattr(self, "_br_width", VIEW_S))

    def _set_breathing_width(self: ECGApp, width: float, at: "Optional[float]" = None) -> None:
        """Show *width* s of trace, the time *at* (s from the trace start;
        None: the middle of the view) kept where it is on the screen."""
        old = self._breathing_width()
        width = float(np.clip(width, VIEW_MIN_S, VIEW_MAX_S))
        view = float(getattr(self, "_br_view", 0.0))
        if at is None:
            at = view + old / 2
        frac = float(np.clip((at - view) / old, 0.0, 1.0)) if old > 0 else 0.5
        self._br_width = width
        self._br_view = at - frac * width
        if hasattr(self, "br_view_zoom"):
            self.br_view_zoom.set(next((n for n, w in VIEW_SPANS if abs(w - width) < 1e-9),
                                       None))
        self._draw_breathing()

    def _breathing_view_zoom(self: ECGApp, name: str) -> None:
        w = dict(VIEW_SPANS).get(name)
        if w is not None:
            self._set_breathing_width(w)

    def _breathing_scroll(self: ECGApp, event: Any) -> None:
        """The mouse wheel: zoom in (up) or out (down) around the time under
        the cursor, on the trace (its window) or on the rate (its span)."""
        which = getattr(self, "_br_which", V_TRACE)
        if event.xdata is None or which not in (V_TRACE, V_RATE):
            return
        if which == V_TRACE:
            t = self.signal.time
            t0 = float(t[0]) if t is not None and len(t) else 0.0
            f = 0.5 if getattr(event, "button", "up") == "up" else 2.0
            self._set_breathing_width(self._breathing_width() * f, float(event.xdata) - t0)
            return
        x = self.signal.raw
        if x is None:
            return
        dur = len(x) / float(self.signal.fs)
        t = self.signal.time
        t0 = float(t[0]) if t is not None and len(t) else 0.0
        at = float(event.xdata) - t0
        old = self._br_rate_span or dur
        lo = self._br_rate_lo if self._br_rate_span else 0.0
        f = 0.5 if getattr(event, "button", "up") == "up" else 2.0
        span = float(np.clip(old * f, RATE_MIN_SPAN, dur))
        self._br_rate_lo = at - (at - lo) * span / old
        self._br_rate_span = None if span >= dur else span
        name = next((n for n, s in RATE_SPANS if s == self._br_rate_span), None)
        self.br_rate_zoom.set(name)
        self._draw_breathing()

    def _breathing_step(self: ECGApp, d: float) -> None:
        self._br_view = getattr(self, "_br_view", 0.0) + d * self._breathing_width()
        self._draw_breathing()

    def _breathing_t0(self: ECGApp) -> float:
        t = self.signal.time
        return float(t[0]) if t is not None and len(t) else 0.0

    def _breathing_click(self: ECGApp, event: Any) -> None:
        """A click on the rate: the trace at that time. On the trace, with
        Annotate Breath: add a breath there, or remove the one clicked; with
        Annotate Noise: the start of a drag (or a click on a noise stretch,
        which removes it, on the release)."""
        which = getattr(self, "_br_which", V_TRACE)
        if event.inaxes is None or event.xdata is None or event.button != 1:
            return
        tb = getattr(self._slots["breathing"], "_toolbar", None)
        if tb is not None and getattr(tb, "mode", ""):
            return                                  # zooming / panning
        t0 = self._breathing_t0()
        if which == V_TRACE and getattr(self, "_br_noise", False):
            self._br_drag = float(event.xdata) - t0
            return
        if which == V_TRACE and getattr(self, "_br_edit", False):
            self._edit_breath_at(float(event.xdata) - t0, pick_s=_pick_s(event),
                                 exact=_shift(event))
            return
        if which != V_RATE:
            return
        self._br_view = float(event.xdata) - t0 - self._breathing_width() / 2
        self._breathing_show(V_TRACE)

    def _breathing_release(self: ECGApp, event: Any) -> None:
        """The end of a Noise drag: a noise stretch from where it started
        to here; no drag (a click): the noise stretch clicked is removed."""
        start = getattr(self, "_br_drag", None)
        self._br_drag = None
        if start is None or not getattr(self, "_br_noise", False):
            return
        end = (float(event.xdata) - self._breathing_t0()
               if event.xdata is not None and event.inaxes is not None
               else getattr(self, "_br_drag_last", start))
        self._br_drag_last = start
        self._breathing_unhover()
        if self._breathing_noise_at(start, end):
            self._after_breathing_edit()

    def _breathing_noise_at(self: ECGApp, start: float, end: float) -> bool:
        """A Noise drag from *start* to *end* (s from the trace start): a
        noise stretch; shorter than NOISE_MIN_S (a click): the noise stretch
        there removed. False: nothing changed."""
        a, b = sorted((float(start), float(end)))
        edits = self._breathing_edits()
        if b - a >= NOISE_MIN_S:
            edits.append({"op": resp.NOISE_OP, "t_start": round(a, 4), "t_end": round(b, 4)})
            return True
        hit = [i for i, e in enumerate(edits) if e.get("op") == resp.NOISE_OP
               and float(e["t_start"]) <= a <= float(e["t_end"])]
        if not hit:
            return False
        del edits[hit[-1]]
        return True

    # ── breaths edited by the user ────────────────────────────────

    def _breathing_edits(self: ECGApp) -> "list[dict]":
        ed = getattr(self.analysis, "breathing_edits", None)
        if ed is None:
            ed = []
            try:
                self.analysis.breathing_edits = ed
            except AttributeError:
                pass
        return ed

    def _apply_breathing_edits(self: ECGApp) -> None:
        """breathing = the breaths as found with the user's edits applied."""
        det = getattr(self.analysis, "breathing_detected", None)
        if det is None:
            det = self.analysis.breathing
            self.analysis.breathing_detected = det
        self.analysis.breathing = resp.apply_edits(det, self._breathing_edits())

    def _breathing_noise(self: ECGApp) -> "list[tuple[float, float]]":
        """The noise stretches marked (s from the trace start), and the gaps
        of missing samples (their automatic noisy regions, ecg.core.gaps):
        no breath is looked for on the bridge across a gap."""
        spans = list(resp.noise_spans(self._breathing_edits()))
        analysis = getattr(self, "analysis", None)
        for r in getattr(analysis, "noise_regions", None) or []:
            if r.get("auto"):
                spans.append((float(r["t_start"]), float(r["t_end"])))
        return sorted(spans)

    def _breathing_refind_later(self: ECGApp) -> None:
        """The noise stretches changed since the breaths were found: find them
        again (same settings) once the user pauses, so none is looked for in
        the noise and the rhythm and thresholds come from the rest."""
        pend = getattr(self, "_br_refind_job", None)
        if pend is not None:
            try:
                self.after_cancel(pend)
            except (tk.TclError, ValueError):
                log.debug("re-find job already gone", exc_info=True)

        def go() -> None:
            self._br_refind_job = None
            if getattr(self, "_br_busy", False):
                self._breathing_refind_later()
                return
            if (self._breathing_current() is not None
                    and self._breathing_noise() != getattr(self, "_br_noise_used", [])):
                st = getattr(self.analysis, "breathing_settings", None) or {}
                self._run_breathing(tune=False, restored=bool(st.get("tuned")))
        self._br_refind_job = self.after(BR_REFIND_MS, go)

    def _after_breathing_edit(self: ECGApp, redraw: bool = True) -> None:
        if self._breathing_noise() != getattr(self, "_br_noise_used", []):
            self._breathing_refind_later()
        self._apply_breathing_edits()
        if redraw:
            self._refresh_breathing_tab(quick=True)
        self._breathing_changed()

    def _breathing_changed(self: ECGApp) -> None:
        """The breaths or the decisions changed: Compare segments' Breathing
        rows follow, a moment after the last of a run of edits (each edit
        does not wait for them)."""
        if getattr(self, "_refresh_compare_breathing", None) is None:
            return
        if getattr(self, "_br_cmp_after", None) is not None:
            try:
                self.after_cancel(self._br_cmp_after)
            except (tk.TclError, ValueError):
                log.debug("Compare refresh job already gone", exc_info=True)

        def run() -> None:
            self._br_cmp_after = None
            refresh = getattr(self, "_refresh_compare_breathing", None)
            if refresh is not None:
                refresh()
        self._br_cmp_after = self.after(400, run)

    def _set_breathing_annotate(self: ECGApp, mode: str) -> None:
        """Annotate Off, Breath (a click adds or removes a breath) or Noise
        (a drag marks a noise stretch, a click on one removes it); either
        shows the Trace."""
        self._br_edit = mode == "Breath"
        self._br_noise = mode == "Noise"
        self._br_drag = None
        if self.br_annotate.get() != mode:
            self.br_annotate.set(mode)
        self._breathing_unhover()
        if mode != "Off" and getattr(self, "_br_which", V_TRACE) != V_TRACE:
            self._breathing_show(V_TRACE)
        self._update_breathing_edit_bar()

    def _toggle_breathing_edit(self: ECGApp) -> None:
        """Annotate Breath on, or back to Off."""
        self._set_breathing_annotate("Off" if getattr(self, "_br_edit", False) else "Breath")

    def _breathing_hover(self: ECGApp, event: Any) -> None:
        """While Edit breaths is on, on the trace: what a click there would
        do, under the mouse before it is made (the breath it would add,
        snapped to the top of the activity, with its burst; the one it
        would remove; or that a breath is there already). Drawn on a
        HoverLayer: the figure is not redrawn as the mouse moves."""
        noise = getattr(self, "_br_noise", False)
        if (not (getattr(self, "_br_edit", False) or noise)
                or getattr(self, "_br_which", V_TRACE) != V_TRACE
                or event.inaxes is None or event.xdata is None):
            self._breathing_unhover()
            return
        tb = getattr(self._slots["breathing"], "_toolbar", None)
        if tb is not None and getattr(tb, "mode", ""):
            self._breathing_unhover()
            return
        res = self._breathing_current()
        if res is None:
            return
        t0 = self._breathing_t0()
        if noise:
            at = float(event.xdata) - t0
            start = getattr(self, "_br_drag", None)
            spans = resp.noise_spans(self._breathing_edits())
            if start is not None:
                self._br_drag_last = at
                a, b = sorted((start, at))
                pv = {"op": "noise", "t_on": a, "t_off": b}
            else:
                hit = [sp for sp in spans if sp[0] <= at <= sp[1]]
                pv = ({"op": "unnoise", "t_on": hit[-1][0], "t_off": hit[-1][1], "t": at}
                      if hit else {"op": "noise?", "t": at})
            key = (pv["op"], round(pv.get("t_on", pv.get("t", 0.0)), 3),
                   round(pv.get("t_off", 0.0), 3))
            layer_for(self._slots["breathing"]).show(
                key, lambda fig: noise_hover_marker(fig, pv, t0))
            return
        pv = resp.edit_preview(res, float(event.xdata) - t0, _pick_s(event), _shift(event))
        key = (pv["op"], round(pv["t"], 3), bool(pv.get("exact")), id(res))
        layer_for(self._slots["breathing"]).show(
            key, lambda fig: breath_hover_marker(fig, res, pv, t0))

    def _breathing_unhover(self: ECGApp) -> None:
        slot = getattr(self, "_slots", {}).get("breathing")
        if slot is not None:
            layer_for(slot).hide()

    def _edit_breath_at(self: ECGApp, t: float, pick_s: float = resp.EDIT_MATCH_S,
                        exact: bool = False) -> None:
        """Add a breath at *t* (s from the trace start), or remove the one
        there (within *pick_s*); *exact* (Shift+click): add one right there."""
        res = self._breathing_current()
        if res is None:
            return
        what = resp.toggle_edit(self._breathing_edits(), res, t, pick_s, exact)
        if what == "exists":
            self.lbl_br_edits.configure(
                text="a breath is already at the top of the activity there: "
                     "click its dot to remove it, or Shift+click to add one "
                     "exactly where you click", text_color=ORANGE)
            return
        self._after_breathing_edit()

    def _undo_breathing_edit(self: ECGApp) -> None:
        ed = self._breathing_edits()
        if ed:
            ed.pop()
            self._after_breathing_edit()

    def _update_breathing_edit_bar(self: ECGApp) -> None:
        if not hasattr(self, "lbl_br_edits"):
            return
        ed = self._breathing_edits()
        n_add = sum(e.get("op") == "add" for e in ed)
        n_rem = sum(e.get("op") == "remove" for e in ed)
        n_noise = sum(e.get("op") == resp.NOISE_OP for e in ed)
        parts = ([f"{n_add} added"] if n_add else []) + ([f"{n_rem} removed"] if n_rem else []) \
            + ([f"{n_noise} noise"] if n_noise else [])
        on = getattr(self, "_br_edit", False) or getattr(self, "_br_noise", False)
        if on:
            text = ("click: add a breath · click a dot: remove it · "
                    "Shift+click: add exactly there"
                    if getattr(self, "_br_edit", False) else
                    "drag: mark noise · click a noise stretch: remove it")
            if parts:
                text = " · ".join(parts) + "  —  " + text
        else:
            text = " · ".join(parts) + (" by you" if parts else "")
            agree = self._breathing_agreement()
            if agree:
                text += "  —  " + agree
        self.lbl_br_edits.configure(text=text, text_color=ORANGE if on else MUTED)
        if ed:
            if not self.btn_br_edit_undo.winfo_manager():
                self.btn_br_edit_undo.pack(side="right", padx=(0, 4), before=self.lbl_br_edits)
        elif self.btn_br_edit_undo.winfo_manager():
            self.btn_br_edit_undo.pack_forget()

    def _breathing_agreement(self: ECGApp) -> str:
        """How much correcting the detection needed, once breaths were added
        or removed: of the breaths as the user left them (outside the noise),
        the share it found, and of the ones it found, the share kept."""
        ed = self._breathing_edits()
        if not any(e.get("op") in ("add", "remove") for e in ed):
            return ""
        sc = breath_eval.correction_score(getattr(self.analysis, "breathing_detected", None),
                                          self._breathing_current(), self._breathing_noise())
        if not sc or not sc["n_ref"] or not sc["n_det"]:
            return ""
        return (f"detection found {100 * sc['sensitivity']:.0f} % of your breaths, "
                f"{100 * sc['ppv']:.0f} % of its own kept")

    # ── reviewing the flagged events ──────────────────────────────

    def _breathing_cand(self: ECGApp) -> "Optional[dict]":
        cands = resp.candidates(self._breathing_current())
        if not cands:
            return None
        self._br_cand_i = int(np.clip(getattr(self, "_br_cand_i", 0), 0, len(cands) - 1))
        return cands[self._br_cand_i]

    def _update_breathing_check(self: ECGApp, cands: "list[dict]", review: "list[dict]") -> None:
        if not cands:
            self._br_check.pack_forget()
            return
        if not self._br_check.winfo_manager():
            self._br_check.pack(fill="x", padx=SPACE_S, pady=(SPACE_S, 0),
                                before=self._br_holder)
        c = self._breathing_cand()
        assert c is not None
        spans = resp.noise_spans(review)
        noisy = resp.in_noise(c, spans)
        t0 = self._breathing_t0()
        what = (f"{c['ratio']:.1f}× the median interval around it" if c["kind"] == "interval"
                else f"{c['ratio']:.1f}× the median burst")
        self.lbl_br_cand.configure(
            text=f"{KIND_NAME[c['kind']].capitalize()} {self._br_cand_i + 1} of {len(cands)} · "
                 f"{t0 + c['t']:.2f} s · {what}" + (" · in noise" if noisy else ""),
            text_color=MUTED if noisy else ORANGE)
        if c.get("maybe") is not None and not noisy:
            if not self.btn_br_maybe.winfo_manager():
                self.btn_br_maybe.pack(side="left", padx=(0, 4))
        else:
            self.btn_br_maybe.pack_forget()
        n_todo = sum(not resp.in_noise(k, spans) for k in cands)
        self.lbl_br_left.configure(
            text=f"{n_todo} doubt{'s' if n_todo != 1 else ''} outside noise · keys ◀ ▶ A"
            if n_todo else "every doubt is in noise")

    def _breathing_goto(self: ECGApp, d: int, idx: "Optional[int]" = None,
                        refresh: bool = False) -> None:
        """The previous / next flagged event (or the one at *idx*), shown in
        the middle of the trace. *refresh*: the tiles too (after a decision
        or an edit: one render for both)."""
        cands = resp.candidates(self._breathing_current())
        if not cands:
            return
        i = (getattr(self, "_br_cand_i", 0) + d) if idx is None else idx
        self._br_cand_i = int(i) % len(cands)
        c = cands[self._br_cand_i]
        self._br_view = (c["t"] + c["t_end"]) / 2 - self._breathing_width() / 2
        self._br_which = V_TRACE
        self.br_views.set(V_TRACE)
        if refresh:
            self._refresh_breathing_tab(quick=True)
            return
        self._update_breathing_check(cands, self._breathing_review())
        self._draw_breathing()

    def _breathing_goto_todo(self: ECGApp, refresh: bool = False) -> None:
        """The first doubt outside noise (else the first one)."""
        cands = resp.candidates(self._breathing_current())
        if not cands:
            if refresh:
                self._refresh_breathing_tab(quick=True)
            return
        spans = resp.noise_spans(self._breathing_review())
        todo = [i for i, c in enumerate(cands) if not resp.in_noise(c, spans)]
        self._breathing_goto(0, (todo or [0])[0], refresh=refresh)

    def _breathing_key(self: ECGApp, key: str) -> None:
        """The keyboard on the Breathing tab: ◀ ▶ the previous / next doubt
        (without any: the trace, one window); A adds the possible breath of
        the long interval shown."""
        try:
            if self.tabs.get() != TAB_BREATHING or not hasattr(self, "_br_check"):
                return
        except Exception:
            return
        has_cands = bool(resp.candidates(self._breathing_current()))
        if key in ("Left", "Right"):
            d = -1 if key == "Left" else 1
            if has_cands and self._br_check.winfo_manager():
                self._breathing_goto(d)
            elif getattr(self, "_br_which", V_TRACE) == V_TRACE:
                self._breathing_step(d)
            return
        if has_cands and key == "a":
            self._breathing_add_maybe()

    def _breathing_add_maybe(self: ECGApp) -> None:
        """Add the possible breath of the long interval shown (an edit, undone
        with Undo edit); the interval, split, is no longer flagged; then the
        next doubt outside noise."""
        c = self._breathing_cand()
        if c is None or c.get("maybe") is None:
            return
        res = self._breathing_current()
        if resp.toggle_edit(self._breathing_edits(), res, float(c["maybe"])) == "exists":
            return
        self._after_breathing_edit(redraw=False)
        self._breathing_goto_todo(refresh=True)

    # ── computing ─────────────────────────────────────────────────

    def _breathing_params(self: ECGApp) -> "tuple[tuple[float, float], tuple[float, float], float]":
        try:
            lo, hi, pre, post, k = (float(self._br_ent[n].get())
                                    for n in ("lo", "hi", "pre", "post", "k"))
        except ValueError:
            raise ValueError("Every setting must be a number.") from None
        if not (0 < lo < hi) or k <= 0 or pre < 0 or post < 0:
            raise ValueError("The band must be 0 < low < high, the blanking ≥ 0 and k > 0.")
        return (lo, hi), (pre, post), k

    def _set_breathing_entries(self: ECGApp, tu: "resp.Tuning") -> None:
        for key, val in (("lo", tu.band[0]), ("hi", tu.band[1]), ("pre", tu.blank_ms[0]),
                         ("post", tu.blank_ms[1]), ("k", tu.k)):
            self._br_ent[key].delete(0, "end")
            self._br_ent[key].insert(0, f"{val:g}")

    def _run_breathing(self: ECGApp, tune: bool = False, restored: bool = False) -> None:
        """Find the breaths with the settings typed, or (*tune*) with the ones
        auto_tune picks for this recording (then written in the entries)."""
        if getattr(self, "_br_busy", False):
            return
        try:
            band, blank, k = self._breathing_params()
            x, fs, rp, _t0 = recording_inputs(self)
        except ValueError as exc:
            self.lbl_br_status.configure(text=str(exc), text_color=ORANGE)
            return
        self._br_busy = True
        for b in (self.btn_br_run, self.btn_br_tune):
            b.configure(state="disabled")
        self.lbl_br_status.configure(
            text="Choosing the settings for this recording…" if tune else
            "Looking for the breathing bursts…", text_color=MUTED)
        box: "dict[str, Any]" = {}
        basis = resp.peaks_basis(rp)
        filepath = self.signal.filepath
        sub = bool(self._br_subtract.get())
        noise = self._breathing_noise()

        def work() -> None:
            try:
                b_, bl_, k_ = band, blank, k
                if tune:
                    tu = resp.auto_tune(x, fs, rp, noise=noise, subtract=sub)
                    box["tune"] = tu
                    b_, bl_, k_ = tu.band, tu.blank_ms, tu.k
                box["res"] = resp.detect_breaths(x, fs, rp, band=b_, k_prominence=k_,
                                                 blank_ms=bl_, noise=noise, subtract=sub)
            except Exception as exc:    # shown, never raised in a thread
                log.warning("breathing: %s", exc)
                box["err"] = str(exc)
            finally:
                box["done"] = True

        threading.Thread(target=work, daemon=True).start()

        def poll() -> None:
            if not box.get("done"):
                self.after(100, poll)
                return
            self._br_busy = False
            if not hasattr(self, "btn_br_run") or not self.btn_br_run.winfo_exists():
                return
            for b in (self.btn_br_run, self.btn_br_tune):
                b.configure(state="normal")
            if self.signal.filepath != filepath:      # another file opened meanwhile
                return
            if "err" in box:
                self.lbl_br_status.configure(text=f"Could not find the breaths: {box['err']}",
                                             text_color=ORANGE)
                return
            if "tune" in box:
                tu = box["tune"]
                self.analysis.breathing_tuning = tu
                self._set_breathing_entries(tu)
                b_, bl_, k_ = tu.band, tu.blank_ms, tu.k
            else:
                self.analysis.breathing_tuning = None
                b_, bl_, k_ = band, blank, k
            self.analysis.breathing_settings = {
                "band": [float(b_[0]), float(b_[1])],
                "blank_ms": [float(bl_[0]), float(bl_[1])], "k": float(k_),
                "subtract": sub, "tuned": "tune" in box or restored}
            self._br_noise_used = noise
            self.analysis.breathing_detected = box["res"]
            self.analysis.breathing = resp.apply_edits(box["res"], self._breathing_edits())
            self.analysis.breathing_basis = basis
            self._refresh_breathing_tab()
            # LF / HF say where the breathing is: its status line and the PSD.
            ctrl = getattr(self, "analysis_ctrl", None)
            if ctrl is not None:
                ctrl.refresh_result_labels()
            if ctrl is not None and (getattr(self.analysis, "results", None) or {}
                                     ).get("hrv_freq") is not None:
                self.plot_ctrl.plot_psd(self.analysis.results)
            refresh = getattr(self, "_refresh_compare_breathing", None)
            if refresh is not None:
                refresh()
        self.after(100, poll)

    # ── export ────────────────────────────────────────────────────

    def _export_breathing_csv(self: ECGApp) -> None:
        res = self._breathing_current()
        if res is None or not res.n:
            return
        from tkinter import filedialog
        path = filedialog.asksaveasfilename(parent=self, defaultextension=".csv",
                                            filetypes=[("CSV", "*.csv")],
                                            initialfile="breaths.csv")
        if path:
            self.write_breathing_csv(path)

    def write_breathing_csv(self: ECGApp, path: str) -> int:
        """One row per breath (recording time); returns the number written."""
        from ecg.io.breathing_export import breath_rows
        t = self.signal.time
        t0 = float(t[0]) if t is not None and len(t) else 0.0
        rows = breath_rows(self._breathing_current(), self._breathing_review(), t0)
        with open(path, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]) if rows else ["breath"])
            w.writeheader()
            w.writerows(rows)
        self.lbl_br_status.configure(text=f"{len(rows)} breaths written to {path}",
                                     text_color=TEXT)
        return len(rows)
