# -*- coding: utf-8 -*-
"""
plot_controller.py
-------------------
PlotController -- rendering analysis results into the matplotlib canvases
(CanvasSlot instances) embedded in the Tk UI: RR/HR tachogram, HRV tables,
PSD, radar, Poincare/non-linear, ECG interval annotation, beat template,
summary tab, arrhythmia detail view, and the main detail/overview signal
plots. Pure rendering -- it reads SignalState/DetectionState/AnalysisState/
UIState and writes into ECGApp's CanvasSlot registry (self.app._slots),
but never mutates analysis results themselves.
"""
from __future__ import annotations

import logging
import math
import textwrap
import tkinter.font as tkfont
from typing import TYPE_CHECKING, Any, Callable, Optional, Sequence

import matplotlib
import matplotlib.ticker
import matplotlib.patches
import matplotlib.colors as mcolors
import numpy as np
import pandas as pd

from ecg.core.models import MouseECG
from ecg.core.models import QT_REPORTED, reported_interval_columns
from ecg.core.analysis import interval_definitions_text, recorded_rr_max
from ecg.core.filtering import downsample_xy_for_display
from ecg.core.wave_template import WaveTemplate
from ecg.core.analysis import (
    ensemble_beats_used, ensemble_short_text,
    intervals_use_legacy_definitions, qt_beat_variability, qtc_rr_column,
    compute_beat_correlation, hrv_freq_is_legacy, hrv_freq_withheld_reason,
    rr_bounds_label, LEGACY_SPECTRAL_TEXT,
    rr_exclusion_text,
    rr_interval_series, rr_timeseries,
    hrv_spectrum_gapped, successive_valid_pairs, rr_asymmetry_indices,
    beat_quality_times,
    MIN_BEATS_SPECTRAL, band_mask, hrv_spectrum, mean_hr_bpm,
    spectral_band_metrics,
)
from ecg.core.metric_table import (
    MIN_PAIRS_ASYMMETRY, MISSING, TIER_ALL, MetricTable, _first_value, asymmetry_text,
    build_metric_table, format_metric, nonlinear_basis_text, quality_tile_texts,
    results_rr_valid, rhythm_cards, rhythm_rows,
)
from ecg.ui.plots import centered_ylim, style_axes, wrap_fig_text
from ecg.ui.state import MIN_VIEW_WINDOW_S
from ecg.ui.wave_editor import WaveTemplateMiniEditor
from ecg.ui.theme import (
    THEME, PLOT, CHART, RED, AMBER, ORANGE, ORANGE_DARK,
    CYAN, BLUE_MID, TEAL_DARK,
    BORDER2, RED_MID, MUTED, GRAY, GRAY_LIGHT, NAVY,
    GREEN, AMBER_DARK, ARTIFACT_TYPE_COLOR,
)
from ecg.ui.tab_keys import TAB_DETECTION

if TYPE_CHECKING:
    from ecg.ui.app import ECGApp

# Below these sizes (inches) a figure is in a card of the Rhythm & HRV page, not
# in an export (10 x 5 in): it drops or shrinks what would collide.
# Noisy regions marked by hand (their RR intervals are left out of HR / HRV).
NOISE_FILL = "#9AA0A6"
NOISE_EDGE = "#5F6368"

_NARROW_FIG_IN = 8.0
_SHORT_FIG_IN = 5.0

log = logging.getLogger("ecg")


def beat_template_overlay(current: "Optional[WaveTemplate]",
                          intervals: "Optional[pd.DataFrame]",
                          ) -> "tuple[Optional[WaveTemplate], str]":
    """(template whose windows the Beat Template plot overlays, title note).

    The displayed intervals record the template that produced them
    (``attrs["wave_template"]``). When the recording's current template
    differs (applied in Landmarks without re-running Intervals, or an old
    session), the windows actually used are drawn and the note says so --
    the overlay must match the numbers on screen."""
    used_raw = intervals.attrs.get("wave_template") if intervals is not None else None
    used = WaveTemplate.from_dict(used_raw) if isinstance(used_raw, dict) else None
    if used is not None and (current is None or current.to_dict() != used.to_dict()):
        note = "  ·  windows used by the displayed intervals"
        if current is not None:
            note += " (current template differs: re-run Intervals)"
        return used, note
    if current is None:
        return None, ""
    return current, f"  ·  template: {current.provenance()}"



def landmark_label_levels(centers: "Sequence[float]", names: "Sequence[str]",
                          ms_per_px: float, char_px: float) -> "list[int]":
    """Row of each label on the mean beat, 0 at the bottom: the first row where it does
    not touch the label before it. QRS onset, Q, S and J sit a few ms apart, and there a
    label is wider than the distance to its neighbour."""
    order = sorted(range(len(centers)), key=lambda i: centers[i])
    levels = [0] * len(centers)
    right_ends: "list[float]" = []
    for i in order:
        half = 0.5 * (len(names[i]) + 2) * char_px * ms_per_px
        for level, end in enumerate(right_ends):
            if centers[i] - half > end:
                break
        else:
            level = len(right_ends)
            right_ends.append(0.0)
        right_ends[level] = centers[i] + half
        levels[i] = level
    return levels


def overview_rr(time: "np.ndarray", peaks: "Optional[np.ndarray]", fs: float,
                max_points: int = 5000) -> "Optional[tuple[np.ndarray, np.ndarray, float, float]]":
    """(time s, RR ms, y low, y high) of the strip over the whole recording: every
    interval between the current peaks, as a picture (no bound applied). The y range
    leaves out the extreme 0.5 %, so that one pause does not flatten the rest."""
    if peaks is None or len(peaks) < 3 or not fs:
        return None
    pk = np.asarray(peaks, dtype=int)
    pk = pk[(pk >= 0) & (pk < len(time))]
    if len(pk) < 3:
        return None
    t, rr = time[pk[1:]], np.diff(pk) / float(fs) * 1000.0
    lo, hi = np.percentile(rr, [0.5, 99.5])
    # Centred on the mean RR (of the intervals inside that range).
    core = rr[(rr >= lo) & (rr <= hi)]
    c = float(np.mean(core)) if len(core) else float(np.mean(rr))
    half = max(c - lo, hi - c)
    half += max(0.15 * half, 0.5)
    if len(rr) > max_points:
        keep = np.linspace(0, len(rr) - 1, max_points).astype(int)
        t, rr = t[keep], rr[keep]
    return t, rr, float(c - half), float(c + half)


def interval_time_series(ivl: "Optional[pd.DataFrame]"
                         ) -> "dict[str, tuple[np.ndarray, np.ndarray, str]]":
    """{name: (R peak time s, value ms, CHART colour key)} for PR and QRS,
    the rows that have them; {} before Measure intervals."""
    if ivl is None or getattr(ivl, "empty", True) or "R_peak_s" not in ivl.columns:
        return {}
    t = pd.to_numeric(ivl["R_peak_s"], errors="coerce").to_numpy(dtype=float)
    out = {}
    for name, col, color in (("PR", "PR_ms", "GREEN_DARK"), ("QRS", "QRS_ms", "BLUE_DARK")):
        if col in ivl.columns:
            v = pd.to_numeric(ivl[col], errors="coerce").to_numpy(dtype=float)
            ok = np.isfinite(t) & np.isfinite(v)
            if ok.sum() > 1:
                out[name] = (t[ok], v[ok], color)
    return out


def measured_landmarks(ivl: "Optional[pd.DataFrame]") -> "dict[str, float]":
    """{label: ms from R} of the landmarks the intervals were measured at,
    each the median of the rows that have it (P onset, QRS onset, J point;
    T end too when QT is reported); {} before Measure intervals. Drawn on the
    mean beat so the landmarks can be checked where they were placed, not
    only the windows they were searched in."""
    if ivl is None or getattr(ivl, "empty", True):
        return {}
    cols = [("P on", "P_onset_ms"), ("QRS on", "QRS_onset_ms"), ("J", "QRS_offset_ms")]
    if QT_REPORTED:
        cols.append(("T end", "T_offset_ms"))
    out: "dict[str, float]" = {}
    for label, col in cols:
        if col in ivl.columns:
            v = pd.to_numeric(ivl[col], errors="coerce").dropna()
            if len(v):
                out[label] = float(v.median())
    return out


def qtc_rr_fit(ivl: "pd.DataFrame") -> "Optional[dict]":
    """QT-RR regression diagnostic: whether the currently selected QTc formula
    (Mitchell/Bazett/Fridericia) actually removed rate-dependence. A well-corrected
    QTc should be roughly flat against RR; a nonzero slope means the correction
    under/over-compensates at this recording's heart-rate range -- exactly the
    check the rodent QTc literature recommends instead of trusting one formula's
    number blindly (Bazett/Fridericia are documented to mis-correct badly at rodent
    RR intervals). None with too few beats or when the fit fails."""
    if "QTc_ms" not in ivl.columns or ivl["QTc_ms"].notna().sum() <= 3:
        return None
    # The RR each QTc was corrected with (RR_prev_ms for a re-paired
    # legacy frame, whose RR_ms is the following RR).
    _rr_col = qtc_rr_column(ivl)
    _qtrr = ivl[[_rr_col, "QTc_ms"]].dropna()
    rr = _qtrr[_rr_col].values.astype(float)
    qtc = _qtrr["QTc_ms"].values.astype(float)
    try:
        from scipy.stats import linregress
        fit = linregress(rr, qtc)
    except Exception as exc:
        log.debug("draw_intervals: QT-RR linregress failed: %s", exc)
        return None
    return {"rr": rr, "qtc": qtc, "slope": fit.slope, "intercept": fit.intercept,
            "r": fit.rvalue, "smoothed": ensemble_beats_used(ivl) > 1}


def draw_qtc_rr(axr: Any, fit: dict, annotate: bool = True) -> None:
    """The QTc-RR scatter and its fit line on *axr*."""
    style_axes(axr)
    rr, qtc = fit["rr"], fit["qtc"]
    axr.scatter(rr, qtc, s=6, color=CHART["ORANGE_DARK"], alpha=0.35, linewidths=0, zorder=2)
    xs = np.array([rr.min(), rr.max()])
    axr.plot(xs, fit["slope"] * xs + fit["intercept"], color=RED, lw=1.3, zorder=3)
    if annotate:
        axr.set_title("QTc–RR", color=CHART["ORANGE_DARK"], fontsize=10, pad=4)
        axr.text(0.5, 0.97,
                 f"slope {fit['slope']:+.3f}  ·  r={fit['r']:.2f}",
                 ha="center", va="top", color=PLOT["muted"], fontsize=8,
                 transform=axr.transAxes,
                 bbox=dict(boxstyle="round,pad=0.2",
                           fc=PLOT["axes"], ec="none", alpha=0.8))
    axr.set_xlabel("Ensemble mean preceding RR (ms)" if fit.get("smoothed")
                   else "Preceding RR (ms)", fontsize=8)
    axr.set_ylabel("QTc (ms)", fontsize=8)


class PlotController:
    def __init__(self, app: "ECGApp") -> None:
        self.app = app
        # draw_overview()'s artist-mutation cache -- see that method.
        self._ov_cache: "Optional[dict]" = None

    # ── Gap-aware RR helpers ──────────────────────────────────────────
    # analyse_core keeps every RR interval in r["rr_ms"] and marks the ones
    # used for HRV in r["rr_valid"] (inside the RR bounds, not spanning a
    # beat removed by artifact correction); HRV is computed on the valid
    # ones only, never bridging an excluded interval. Results restored from
    # a session saved before rr_valid existed (and the pre-Analyze live
    # tachogram) fall back to recomputing the mask from the bounds.
    @staticmethod
    def _rr_valid(r: dict) -> np.ndarray:
        return results_rr_valid(r)

    def _report_window(self) -> "tuple":
        """(t_start, t_end) the current results were computed on (0 = signal
        start / end) -- the window entries can be edited afterwards."""
        a = self.app.analysis
        win = getattr(a, "analysed_window", None)
        return tuple(win) if win is not None else (a.t_start, a.t_end)

    def _signal_end_s(self) -> "Optional[float]":
        """Time of the last sample of the loaded signal (s), None without one."""
        t = self.app.signal.time
        return float(t[-1]) if t is not None and len(t) else None

    @classmethod
    def _rr_exclusion(cls, r: dict) -> "tuple[int, float]":
        """(n excluded RR intervals, % of all intervals) for result dict *r*."""
        hr = r.get("hr") or {}
        if "n_excluded" in hr:
            return int(hr["n_excluded"]), float(hr.get("excluded_pct", 0.0))
        valid = cls._rr_valid(r)
        n_ex  = int((~valid).sum())
        return n_ex, (100.0 * n_ex / len(valid) if len(valid) else 0.0)

    def draw_arr_detail(self) -> None:
        """Draw ECG strip for the selected arrhythmia event, with editable R peaks."""
        if self.app.signal.filtered is None or self.app.signal.time is None:
            return

        sig_flt  = self.app.signal.filtered
        time     = self.app.signal.time
        fs       = self.app.signal.fs

        try:
            win = float(self.app.ent_arr_win.get())
        except Exception:
            win = self.app.analysis.arr_win
        win = max(MIN_VIEW_WINDOW_S, win)
        self.app.analysis.arr_win = win

        t_start = self.app.analysis.arr_nav_pos
        t_end   = min(float(time[-1]), t_start + win)
        # Index-slice instead of a full-length boolean mask: `time` is always
        # uniformly spaced (np.arange(n)/fs), so the window bounds map
        # directly to a sample-index range. A full `(time >= t0) & (time <= t1)`
        # mask costs O(n_samples_total) on every redraw — this view redraws on
        # every navigation step/click, which becomes noticeably slow on long
        # or high-fs recordings. Slicing is O(window size) instead.
        i0 = max(0, int(t_start * fs))
        i1 = min(len(time), int(t_end * fs) + 1)
        mask_t  = slice(i0, i1)

        # Peak arrays
        rp_ok    = self.app.detection.rpeaks_ok    if self.app.detection.rpeaks_ok    is not None else np.array([])
        rp_excl  = self.app.detection.rpeaks_manual_excl  if self.app.detection.rpeaks_manual_excl  is not None else np.array([])
        rp_added = self.app.detection.rpeaks_manual_added if self.app.detection.rpeaks_manual_added is not None else np.array([])

        def _in_win(idx: np.ndarray) -> np.ndarray:
            return (idx / fs >= t_start) & (idx / fs <= t_end)

        mask_ok    = _in_win(rp_ok)    if len(rp_ok)    else np.array([], bool)
        mask_excl  = _in_win(rp_excl)  if len(rp_excl)  else np.array([], bool)
        mask_added = _in_win(rp_added) if len(rp_added) else np.array([], bool)

        # Selected event span
        ev = (self.app.analysis.arrhythmia_events[self.app.analysis.arr_selected_idx]
              if 0 <= self.app.analysis.arr_selected_idx < len(self.app.analysis.arrhythmia_events)
              else None)
        ev_t_start = ev.t_start if ev else None
        ev_t_end   = ev.t_end   if ev else None
        sev_color  = {"alert": RED_MID, "warning": AMBER, "info": BLUE_MID
                      }.get(ev.severity, MUTED) if ev else MUTED
        ev_label   = ev.label if ev else ""
        edit_mode  = self.app.analysis.arr_edit_mode

        n_in_win   = int(mask_ok.sum())
        t_amp      = self.app.detection.thresh_amp

        def draw(fig):
            ax = fig.add_subplot(111)
            style_axes(ax)

            # ECG trace
            ax.plot(time[mask_t], sig_flt[mask_t],
                    color=PLOT.get("signal", CYAN), lw=0.9, zorder=2,
                    label="Filtered ECG")

            # Event span highlight
            if ev_t_start is not None and ev_t_end is not None:
                _span_lo = max(ev_t_start, t_start)
                _span_hi = min(max(ev_t_end, ev_t_start + 0.05), t_end)
                if _span_lo < t_end and _span_hi > t_start:
                    ax.axvspan(_span_lo, _span_hi,
                               color=sev_color, alpha=0.14, zorder=1, linewidth=0)
                    ax.axvline(ev_t_start, color=sev_color, lw=1.0, ls="--",
                               alpha=0.7, zorder=3)
                    if ev_t_end > t_start:
                        ax.axvline(min(ev_t_end, t_end), color=sev_color,
                                   lw=1.0, ls="--", alpha=0.7, zorder=3)
                    # Label inside the span
                    _lx = max(ev_t_start, t_start) + 0.02
                    if _lx < t_end:
                        ylo, yhi = ax.get_ylim()
                        ax.text(_lx, yhi * 0.90, ev_label,
                                ha="left", va="top", fontsize=8, color=sev_color,
                                fontweight="bold", zorder=8,
                                bbox=dict(boxstyle="round,pad=0.2",
                                          fc=PLOT.get("bg",NAVY),
                                          ec=sev_color, alpha=0.85, lw=0.8))

            # R peaks
            if mask_excl.any():
                ax.scatter(rp_excl[mask_excl] / fs, sig_flt[rp_excl[mask_excl]],
                           color=RED, s=90, zorder=6, marker="x", linewidths=2,
                           label="Excluded")
            if mask_ok.any():
                ax.scatter(rp_ok[mask_ok] / fs, sig_flt[rp_ok[mask_ok]],
                           color=PLOT.get("rpeak_ok","#00E676"), s=55, zorder=5,
                           marker="o", label="Accepted")
            if mask_added.any():
                ax.scatter(rp_added[mask_added] / fs, sig_flt[rp_added[mask_added]],
                           color=CYAN, s=140, zorder=7,
                           marker="*", linewidths=1.2, edgecolors=TEAL_DARK,
                           label="Added")

            ax.axhline(t_amp, color=PLOT.get("threshold",AMBER_DARK),
                       lw=1.2, ls="--", alpha=0.6)
            # Pin the x-range to the requested window (no autoscale margins)
            # so the axes limits always equal arr_nav_pos..arr_nav_pos+win --
            # the scroll-zoom handler reads them back as the current view.
            ax.set_xlim(t_start, t_end if t_end > t_start else t_start + win)
            ax.set_xlabel("Time (s)")
            ax.set_ylabel("Amplitude (norm.)")

            edit_tag = "  ·  EDIT" if edit_mode else ""
            ax.set_title(
                f"{t_start:.2f}–{t_end:.2f} s  ·  {n_in_win} peaks{edit_tag}",
                loc="left",
                color=ORANGE if edit_mode else PLOT.get("text",GRAY_LIGHT),
                fontsize=9,
            )
            ax.legend(framealpha=0, loc="upper right", fontsize=8)

        self.app._slots["arr_detail"].update(draw)


    def _draw_overview_cursor(self, ax, t_start: float, t_end: float) -> list:
        """Draw the current-window highlight (the scrubber's draggable
        "cursor": a shaded span + two boundary lines) on *ax*.

        Returns the created artists so draw_overview()'s fast path can
        .remove() them before drawing the next position, instead of
        clearing/rebuilding the whole figure for a cursor move.
        """
        span  = ax.axvspan(t_start, t_end, color=ORANGE, alpha=0.16, zorder=6, linewidth=0)
        line1 = ax.axvline(t_start, color=ORANGE, lw=1.0, alpha=0.8, zorder=7)
        line2 = ax.axvline(t_end, color=ORANGE, lw=1.0, alpha=0.8, zorder=7)
        return [span, line1, line2]

    def draw_overview(self) -> None:
        """Full-recording scrubber strip above the detail plot.

        The RR intervals of the whole recording once there are peaks (a flat
        line before), plus a "current
        window" highlight recomputed fresh from live ui.nav_pos/ent_window on
        every call (never cached, so drag/scrub always reflects the true
        position) -- the highlight is the scrubber's draggable "cursor".
        Click/drag navigation is wired by NavigationController.on_overview_*,
        not here -- this method only renders. No-ops gracefully if no
        signal is loaded yet.

        The STATIC parts of this plot (baseline, annotation/noise marks,
        axis/tick/spine setup) only depend on the recording and the
        annotation/noise lists, which change far less often than nav_pos
        does -- they used to be torn down and rebuilt via a full
        fig.clear() + add_subplot() + constrained-layout resolve on EVERY
        navigation step (arrow key, Go, spike stepper, minimap drag tick).
        Cached here (self._ov_cache, keyed on what actually invalidates
        them) and only the 3 small cursor artists get removed/redrawn on an
        ordinary nav-pos update -- far cheaper. Falls back to a full
        rebuild whenever the cache key changes OR the cached axes is no
        longer part of the slot's current figure (resize/theme-rebuild/
        first draw), so a missed invalidation case degrades to the
        (correct, just slower) old behaviour rather than drawing wrong.
        """
        time = self.app.signal.time
        if time is None:
            return
        t_max = float(time[-1])

        try:
            win = float(self.app.ent_window.get())
            if not (0 < win < 1e6):
                win = 10.0
        except Exception:
            win = 10.0
        t_start = self.app.ui.nav_pos
        t_end   = min(t_max, t_start + win)
        _ann_snap  = list(self.app.analysis.annotations)
        _noise_snap = list(self.app.analysis.noise_regions)

        slot = self.app._slots.get("overview")
        if slot is None:
            return
        peaks = self.app.detection.rpeaks_ok

        # Everything that affects the STATIC parts of this plot -- NOT
        # t_start/t_end, which the fast path below handles on every call.
        key = (
            id(time), t_max, id(peaks), len(peaks) if peaks is not None else 0,
            tuple((a.get("t_start"), a.get("t_end"), a.get("color")) for a in _ann_snap),
            tuple((p.get("t_start"), p.get("t_end")) for p in _noise_snap),
        )

        cache = self._ov_cache
        if (cache is not None and cache["key"] == key and cache["ax"] in slot.fig.axes
                and slot._pending is None):     # a deferred draw would undo the fast path
            ax = cache["ax"]
            for artist in cache["cursor_artists"]:
                try:
                    artist.remove()
                except (ValueError, NotImplementedError, AttributeError):
                    log.debug("overview cursor artist already removed", exc_info=True)
            cache["cursor_artists"] = self._draw_overview_cursor(ax, t_start, t_end)
            slot.canvas.draw_idle()
            return

        # Full (re)build -- first draw, recording/annotations changed, or
        # the cached axes was invalidated by something external (resize,
        # theme rebuild).
        def draw(fig):
            ax = fig.add_subplot(111)
            style_axes(ax)
            rr = overview_rr(time, peaks, self.app.signal.fs)
            if rr is None:
                ax.plot([float(time[0]), t_max], [0, 0], color=PLOT["signal"], lw=1.5,
                        alpha=0.6, zorder=2)
            else:
                ax.plot(rr[0], rr[1], color=PLOT["signal"], lw=0.8, zorder=2)
                # On a panel-coloured backing: it was written over the trace.
                ax.text(0.004, 0.94, f"RR · whole recording · {rr[2]:.0f}–{rr[3]:.0f} ms",
                        transform=ax.transAxes, ha="left", va="top", fontsize=7,
                        color=PLOT["muted"], zorder=8,
                        bbox=dict(boxstyle="round,pad=0.2", fc=PLOT["axes"], ec="none",
                                  alpha=0.85))

            # Event marks -- annotation/noisy-region start times across the
            # WHOLE recording, not just the current window. Cheap: a handful
            # of axvline calls off lists already in memory, no per-sample
            # signal work (that's what made the old envelope-plot minimap
            # slow) -- gives the scrubber some context beyond a flat line.
            for ann in _ann_snap:
                ax.axvline(float(ann["t_start"]), color=ann.get("color", ORANGE_DARK),
                           lw=1.4, alpha=0.7, zorder=4)
            for pp in _noise_snap:
                ax.axvspan(float(pp["t_start"]), float(pp["t_end"]), color=NOISE_EDGE,
                           alpha=0.35, zorder=3, linewidth=0)

            cursor_artists = self._draw_overview_cursor(ax, t_start, t_end)

            ax.set_xlim(float(time[0]), t_max)
            ax.set_ylim(*(rr[2:] if rr is not None else (-1, 1)))
            ax.set_yticks([])
            # Strip is short and wide -- a handful of adaptive ticks stay
            # readable, where matplotlib's default spacing would crowd or
            # get clipped entirely at this height.
            ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(nbins=6))
            ax.tick_params(axis="x", labelsize=8, colors=PLOT["muted"])
            ax.margins(x=0)
            for sp in ("top", "right", "left"):
                ax.spines[sp].set_visible(False)

            self._ov_cache = {"ax": ax, "key": key, "cursor_artists": cursor_artists}

        slot.update(draw)

    def draw_detail(self, t_start: float | None = None) -> None:
        """Draw the time-windowed detail view with peak markers.

        The active signal (raw or filtered) is drawn at full opacity; the
        other signal is drawn as a ghost at 20 % opacity so the filtering
        effect is always visible.  Peak markers are computed from the filtered
        signal regardless of mode — they are not re-detected on toggle.

        Also handles two extra states, both display-only (no detection state
        is touched):
        • Raw-only (just opened, Preview Detection not yet run): signal_flt
          is None, so only the raw trace is drawn, with no peaks/threshold.
        • Filter preview overlay (self.app.ui.filter_preview_on): an on-the-fly
          filtered version of the visible window, computed from the current
          filter widget values, overlaid on the raw trace so the user can
          judge filter settings before committing to Preview Detection.
        """
        if self.app.signal.time is None:
            return

        sig_flt = self.app.signal.filtered
        sig_raw = self.app.signal.raw_norm
        time    = self.app.signal.time
        fs      = self.app.signal.fs
        raw_only = sig_flt is None
        # Force "show raw" while no filtered signal exists yet — there is
        # nothing else to display, and the toggle would otherwise blank the plot.
        show_raw = self.app.ui.show_raw or raw_only

        try:
            win = float(self.app.ent_window.get())
            if not (0 < win < 1e6):
                win = 10.0
        except Exception:
            win = 10.0

        if t_start is None:
            t_start = self.app.ui.nav_pos
        t_end  = min(time[-1], t_start + win)
        # Index-slice instead of a full-length boolean mask: `time` is always
        # uniformly spaced (np.arange(n)/fs), so the window bounds map
        # directly to a sample-index range. A full `(time >= t0) & (time <= t1)`
        # mask costs O(n_samples_total) on every redraw; in edit mode this
        # runs up to ~33x/sec (hover throttle), so on long/high-fs recordings
        # that cost is easily noticeable. Slicing is O(window size) instead.
        _i0 = max(0, int(t_start * fs))
        _i1 = min(len(time), int(t_end * fs) + 1)
        mask_t = slice(_i0, _i1)

        # ── Filter preview overlay (before/after) ──────────────────────────
        # Computed for the visible window only — cheap, display-only, never
        # touches signal_flt or detection state. Works both pre- and
        # post-Preview Detection so the user can audition new filter values.
        filt_preview = None
        if self.app.ui.filter_preview_on:
            filt_preview = self.app._compute_filter_preview_segment(t_start, t_end)

        def _time_for(sig: np.ndarray | None) -> np.ndarray:
            if sig is None or len(sig) == len(time):
                return time
            log.warning(
                "Time axis length %d does not match signal length %d; truncating for plotting",
                len(time), len(sig)
            )
            return time[:len(sig)]

        def _window_mask(sig: np.ndarray | None) -> np.ndarray:
            if sig is None or len(sig) == len(time):
                return np.arange(len(time))[mask_t]
            t = time[:len(sig)]
            return (t >= t_start) & (t <= t_end)

        rp_ok          = self.app.detection.rpeaks_ok  if self.app.detection.rpeaks_ok  is not None else np.array([])
        rp_rej         = self.app.detection.rpeaks_rej if self.app.detection.rpeaks_rej is not None else np.array([])
        rp_excl        = self.app.detection.rpeaks_manual_excl  if self.app.detection.rpeaks_manual_excl  is not None else np.array([])
        rp_added       = self.app.detection.rpeaks_manual_added if self.app.detection.rpeaks_manual_added is not None else np.array([])
        t_amp          = self.app.detection.thresh_amp
        t_frac         = float(self.app.sl_thr.get()) if self.app.sl_thr is not None else 0.0
        edit_mode      = self.app.detection.edit_mode
        no_filter_mode  = self.app.signal.no_filter_mode
        signal_inverted = self.app.signal.inverted
        _ann_snap       = list(self.app.analysis.annotations)

        def _in_view(idx: np.ndarray) -> np.ndarray:
            return (idx / fs >= t_start) & (idx / fs <= t_end)

        mask_ok    = _in_view(rp_ok)    if len(rp_ok)    else np.array([], bool)
        mask_rej   = _in_view(rp_rej)   if len(rp_rej)   else np.array([], bool)
        mask_excl  = _in_view(rp_excl)  if len(rp_excl)  else np.array([], bool)
        mask_added = _in_view(rp_added) if len(rp_added) else np.array([], bool)
        n_in_view  = int(mask_ok.sum())
        n_excl     = int(mask_excl.sum())
        n_added_view = int(mask_added.sum())

        _art_snap = list(self.app.analysis.artifact_candidates)
        _art_removed_by_type: dict[str, np.ndarray] = {}
        if sig_flt is not None and _art_snap:
            for _cat in ("nonphysio", "ectopic", "duplicate"):
                _samps = np.array(
                    [c["sample"] for c in _art_snap
                     if c.get("decision") == "remove" and c.get("type") == _cat],
                    dtype=int)
                if len(_samps):
                    _samps = _samps[_in_view(_samps)]
                    if len(_samps):
                        _art_removed_by_type[_cat] = _samps

        _noise_snap = list(self.app.analysis.noise_regions)

        # Accepted beats that 0 other detection methods confirmed (Check
        # Agreement, detection_controller.py) -- cleared whenever detection
        # re-runs, so a stale set can't linger and mislabel a beat that
        # moved.
        _disagree = self.app.detection.agreement_disagree_samples
        _disagree_view = (_disagree[_in_view(_disagree)]
                           if _disagree is not None and len(_disagree) else np.array([], dtype=int))

        # ── Per-accepted-peak confidence → marker alpha ─────────────────────
        # all_candidates/all_prominences are the pre-threshold detector
        # output (same array position/order); "prominence" is a continuous
        # per-candidate strength score for every method (the ML detector's
        # is a real classifier probability, see detect_peaks_ml), previously
        # only ever used as a single global threshold cutoff. Reusing it
        # here to fade weak-but-accepted beats lets a user spot "worth
        # double-checking" beats directly in the trace instead of only via
        # the pass/fail threshold slider. Purely visual -- doesn't change
        # which peaks are accepted.
        # Cached (see _ensure_alpha_cache) -- was rebuilt from whole-
        # recording arrays with pure-Python dict/list work on every single
        # redraw, including every hover tick in Edit mode.
        rp_ok_alpha = self._ensure_alpha_cache()
        if rp_ok_alpha is None or len(rp_ok_alpha) != len(rp_ok):
            rp_ok_alpha = np.full(len(rp_ok), 0.95, dtype=float)

        primary_sig   = sig_raw   if show_raw else sig_flt
        primary_color = PLOT["raw"]      if show_raw else PLOT["filtered"]
        ghost_sig     = sig_flt   if show_raw else sig_raw
        ghost_color   = PLOT["filtered"] if show_raw else PLOT["raw"]
        if raw_only:
            label_mode = "Raw (not yet analysed)"
        elif no_filter_mode:
            label_mode = "Unfiltered" if not show_raw else "Raw (no filter)"
        else:
            label_mode = "Raw" if show_raw else "Filtered"

        def draw(fig):
            ax = fig.add_subplot(111)
            style_axes(ax)
            # Detail-plot-only typography/contrast bump (Phase 3a) — scoped
            # here, not in style_axes(), so the other plots sharing it are
            # unaffected: this is the app's single most-stared-at view.
            ax.tick_params(axis="both", labelsize=10, colors=PLOT["text"])
            ax.grid(True, color=PLOT["grid"], lw=0.5, alpha=0.85)

            # ── Noisy regions (their RR intervals are left out of HR / HRV) ──
            # Rendered BEHIND the trace (zorder=0.5 < ghost trace's zorder=1),
            # unlike annotation spans (zorder=6, drawn OVER the trace) -- these
            # read as ambient background context. Uses ax.get_xaxis_transform()
            # (data-x, axes-fraction-y) rather than ax.get_ylim() for the label
            # position -- the annotation block's ax.get_ylim() read below only
            # works because it runs AFTER the trace is plotted; this block runs
            # BEFORE, so ax.get_ylim() would still be the (0,1) default here.
            for pp in _noise_snap:
                p0, p1 = float(pp["t_start"]), float(pp["t_end"])
                if p1 < t_start or p0 > t_end:
                    continue
                ax.axvspan(max(p0, t_start), min(p1, t_end),
                           facecolor=NOISE_FILL, edgecolor=NOISE_EDGE, hatch="///",
                           alpha=0.35, zorder=0.5, linewidth=0)
                for _px in (p0, p1):
                    if t_start <= _px <= t_end:
                        ax.axvline(_px, color=NOISE_EDGE, lw=1.0, ls=":",
                                   alpha=0.55, zorder=3.5)
                note = pp.get("note", "") or "noise"
                if note:
                    _lx = p0 if t_start <= p0 <= t_end else (p0 + p1) / 2
                    if t_start <= _lx <= t_end:
                        ax.text(_lx + 0.01, 0.04, note, transform=ax.get_xaxis_transform(),
                                ha="left", va="bottom", fontsize=8,
                                color=NOISE_EDGE, fontweight="bold", zorder=3.5,
                                bbox=dict(boxstyle="round,pad=0.2", fc="white",
                                          ec=NOISE_EDGE, alpha=0.75, lw=0.7))

            # Ghost trace — suppressed in no-filter mode (signals identical)
            # and in raw-only mode (no filtered signal exists yet).
            if ghost_sig is not None and not no_filter_mode and not raw_only:
                t_ghost = _time_for(ghost_sig)
                m_ghost = _window_mask(ghost_sig)
                ax.plot(t_ghost[m_ghost], ghost_sig[m_ghost],
                        color=ghost_color, lw=0.5, alpha=0.22, zorder=1,
                        label="Filtered" if show_raw else "Raw")

            # Primary trace
            if primary_sig is not None:
                t_primary = _time_for(primary_sig)
                m_primary = _window_mask(primary_sig)
                ax.plot(t_primary[m_primary], primary_sig[m_primary],
                        color=primary_color, lw=0.9, zorder=2, label=label_mode)

            # ── Filter preview overlay (before/after, current widget values) ───
            # Independent of raw/filtered toggle and of raw_only state — shows
            # what Preview Detection WOULD produce with the current filter
            # settings, computed live on just the visible window.
            if filt_preview is not None:
                t_fp, raw_fp, filt_fp = filt_preview
                ax.plot(t_fp, filt_fp, color=PLOT["signal"], lw=1.1,
                        zorder=3, alpha=0.9, label="Filtered (preview)")

            # Rejected candidates (light grey circles)
            if mask_rej.any() and sig_flt is not None:
                ax.scatter(rp_rej[mask_rej] / fs, sig_flt[rp_rej[mask_rej]],
                           color=PLOT["rpeak_bad"], s=30, zorder=4,
                           marker="o", label="Rejected", alpha=0.5)
            # Manually excluded peaks (red X markers)
            if mask_excl.any() and sig_flt is not None:
                ax.scatter(rp_excl[mask_excl] / fs, sig_flt[rp_excl[mask_excl]],
                           color=RED, s=90, zorder=6,
                           marker="x", linewidths=2,
                           label=f"Excluded ({n_excl})")
            # Accepted peaks (green dots, faded by detection confidence —
            # see rp_ok_alpha above)
            if mask_ok.any() and sig_flt is not None:
                _rgb = mcolors.to_rgb(PLOT["rpeak_ok"])
                _rgba = np.tile(_rgb + (1.0,), (int(mask_ok.sum()), 1))
                _rgba[:, 3] = rp_ok_alpha[mask_ok]
                ax.scatter(rp_ok[mask_ok] / fs, sig_flt[rp_ok[mask_ok]],
                           color=_rgba, s=55, zorder=5,
                           marker="o", label="Accepted (paler = lower confidence)")
            # Cross-method disagreement ring — hollow amber ring around an
            # accepted beat that 0 other detection methods confirmed
            # (Check Agreement). Drawn OVER the accepted dot (zorder 5.5)
            # so it reads as "flag on this beat", not a competing marker.
            if len(_disagree_view) and sig_flt is not None:
                ax.scatter(_disagree_view / fs, sig_flt[_disagree_view],
                           s=140, zorder=5.5, marker="o",
                           facecolors="none", edgecolors=AMBER, linewidths=1.8,
                           label=f"Unconfirmed ({len(_disagree_view)})")
            # Manually added peaks (cyan star — rendered on top of everything)
            if mask_added.any() and sig_flt is not None:
                ax.scatter(rp_added[mask_added] / fs, sig_flt[rp_added[mask_added]],
                           color=CYAN, s=140, zorder=7,
                           marker="*", linewidths=1.2, edgecolors=TEAL_DARK,
                           label=f"Added ({n_added_view})")

            # ── Artifact-review markers ─────────────────────────────────────
            # A beat removed via Artifact Review otherwise vanishes with no
            # trace. zorder=4.5 sits just above "rejected" (never-accepted
            # candidates, z4) and below current-state markers (accepted z5,
            # excluded z6, added z7) -- these are historical/audit markers, so
            # a current-state marker at the same position stays dominant.
            for _cat, _samps in _art_removed_by_type.items():
                _col = ARTIFACT_TYPE_COLOR[_cat]
                ax.scatter(_samps / fs, sig_flt[_samps],
                           color=_col, s=45, zorder=4.5,
                           marker="v", linewidths=1.0, edgecolors=_col, alpha=0.85,
                           label=f"Artifact removed ({_cat})")

            # The hover preview (edit mode: where a click puts a peak) is
            # not drawn here: it moves with the mouse on a HoverLayer over
            # this render (DetectionController.flush_hover_redraw).

            # ── Annotation spans ─────────────────────────────────────────
            for ann in _ann_snap:
                t0  = float(ann["t_start"])
                t1  = float(ann["t_end"])
                col = ann.get("color", ORANGE_DARK)
                lbl = ann.get("label", "")
                if t1 < t_start or t0 > t_end:
                    continue
                _ylo, _yhi = ax.get_ylim()
                ax.axvspan(max(t0, t_start), min(t1, t_end),
                           color=col, alpha=0.12, zorder=6, linewidth=0)
                for _tx in (t0, t1):
                    if t_start <= _tx <= t_end:
                        ax.axvline(_tx, color=col, lw=1.2, ls="-",
                                   alpha=0.8, zorder=7)
                # Label: prefer at left edge, else at midpoint
                _lx = t0 if t_start <= t0 <= t_end else (t0 + t1) / 2
                if lbl and t_start <= _lx <= t_end:
                    ax.text(_lx + 0.01, _yhi * 0.96, lbl,
                            ha="left", va="top", fontsize=8,
                            color=col, fontweight="bold", zorder=8,
                            bbox=dict(boxstyle="round,pad=0.2",
                                      fc="white", ec=col, alpha=0.88, lw=0.8))

            if not raw_only:
                ax.axhline(t_amp, color=PLOT["threshold"], lw=1.4, ls="--",
                           label=f"Threshold ({t_frac:.2f} → {t_amp:.2f} norm.)")
            ax.set_xlabel("Time (s)", fontsize=11, fontweight="bold")
            ax.set_ylabel("Amplitude (norm.)", fontsize=11, fontweight="bold")
            filter_tag    = ""   # no_filter is the default — no need for a warning tag
            inverted_tag  = "  ·  ↕ auto-inverted" if signal_inverted else ""
            if edit_mode:
                title_suffix = "  ·  EDIT — L-click: exclude/restore   R-click: add/replace"
            else:
                title_suffix = ""
            title_color  = ORANGE if edit_mode else PLOT["text"]
            if raw_only:
                ax.set_title(
                    f"Detail  {t_start:.1f}–{t_end:.1f} s  ·  {label_mode}"
                    "  ·  click Detect Peaks to filter & find R-peaks",
                    loc="left", color=title_color)
            else:
                ax.set_title(
                    f"Detail  {t_start:.1f}–{t_end:.1f} s  ·  {n_in_view} peaks"
                    f"  ·  {label_mode}{filter_tag}{inverted_tag}{title_suffix}",
                    loc="left", color=title_color)
            # Lower right, not upper right -- the threshold line (roughly
            # mid-height on the typical 0-7 amplitude scale) and the tallest
            # accepted-peak markers both tend to sit under an upper-right
            # legend in zoomed views. A semi-opaque panel-matched background
            # keeps it readable over the trace instead of floating text.
            # One row in headroom added above the trace: inside the data it
            # hid beats (lower right) or the tallest peaks (upper right).
            ax.autoscale_view()
            _y0, _y1 = ax.get_ylim()
            ax.set_ylim(_y0, _y1 + 0.16 * (_y1 - _y0))
            ax.legend(loc="upper right", ncol=4, fontsize=7.5, framealpha=0.85,
                      facecolor=PLOT["axes"], edgecolor=PLOT["border"],
                      labelcolor=PLOT.get("text", "#333"),
                      borderpad=0.3, handlelength=1.4, columnspacing=1.0)

        self.app._slots["detail"].update(draw)

    def _ensure_beat_corr_cache(self) -> bool:
        """Lazily compute+cache per-beat template correlation for the
        Detection tab's Quality mini-plot.

        Identity-checked against rpeaks_ok, not recomputed on every redraw:
        rpeaks_ok is always reassigned (never mutated in place) at its one
        recompute point (detection_controller.py's run_detection(), which
        every Edit Peaks/Undo/Redo/Free Placement/threshold change funnels
        through), so an `is` check here is a correct, self-invalidating
        cache-validity test.

        The actual recompute is debounced (250ms), not run inline the
        moment the cache goes stale: compute_beat_correlation() is real
        per-beat linear algebra over every accepted beat in the WHOLE
        recording, and run_detection() reassigns rpeaks_ok on every single
        threshold-slider tick / peak-edit click, so without debouncing this
        ran synchronously on the main thread on every one of those -- for a
        long/high-beat-count recording, easily tens to hundreds of ms of
        stutter per tick during a drag. While a recompute is pending, the
        PREVIOUS peak set's cached correlation is returned (a brief, bounded
        staleness during active editing -- the same trade-off the minimap's
        scroll-zoom resync and drag-scrub already make elsewhere in this
        file) rather than blocking; draw_detail_rrhr() gets redrawn once the
        debounced recompute actually lands. Returns False if there's no
        data to compute from / show yet.
        """
        d = self.app.detection
        if d.rpeaks_ok is d._beat_corr_for:
            return d.beat_corr is not None
        if d.corr_debounce_id is not None:
            self.app.after_cancel(d.corr_debounce_id)
        d.corr_debounce_id = self.app.after(250, self._flush_beat_corr_recompute)
        return d.beat_corr is not None

    def _flush_beat_corr_recompute(self) -> None:
        d = self.app.detection
        d.corr_debounce_id = None
        sig_flt = self.app.signal.filtered
        fs = self.app.signal.fs
        if sig_flt is None or fs is None or d.rpeaks_ok is None or len(d.rpeaks_ok) < 3:
            d.beat_corr = d.beat_corr_peaks = None
            d._beat_corr_for = d.rpeaks_ok
        else:
            # Beat window sized from the shortest interval inside the user's
            # RR bounds -- the same ones Analyze's beat template uses.
            rr_lo, rr_hi = self.app.analysis_ctrl.hrv_rr_bounds(quiet=True)
            r = compute_beat_correlation(sig_flt, d.rpeaks_ok, fs, rr_lo, rr_hi)
            d.beat_corr = r["beat_corr"]
            d.beat_corr_peaks = r["valid_rp"]
            d._beat_corr_for = d.rpeaks_ok
        # Redraw just the RR/HR/Quality panel so the fresh (or now-cleared)
        # correlation data actually appears once it lands.
        self.draw_detail_rrhr()

    def _ensure_alpha_cache(self) -> "Optional[np.ndarray]":
        """Lazily compute+cache draw_detail()'s per-accepted-peak confidence
        alpha (rp_ok_alpha), same identity-cache pattern as
        _ensure_beat_corr_cache() above.

        Without this, the dict-build + list-comprehension over
        all_candidates/all_prominences (whole-recording arrays) ran on
        every single draw_detail() call -- including every ~30ms mouse-
        hover tick while in Edit mode -- with a cost that scaled with total
        recording peak count, not window size.
        """
        d = self.app.detection
        if d.rpeaks_ok is d._alpha_cache_for:
            return d.rp_ok_alpha
        rp_ok = d.rpeaks_ok if d.rpeaks_ok is not None else np.array([])
        rp_ok_alpha = np.full(len(rp_ok), 0.95, dtype=float)
        _cands = d.all_candidates
        _proms = d.all_prominences
        if (_cands is not None and _proms is not None
                and len(_cands) == len(_proms) and len(_cands) and len(rp_ok)):
            _prom_lookup = dict(zip(_cands.tolist(), _proms.tolist()))
            _rp_proms = np.array([_prom_lookup.get(int(p), np.nan) for p in rp_ok])
            _finite = np.isfinite(_rp_proms)
            if _finite.sum() >= 2:
                _lo, _hi = np.nanpercentile(_rp_proms[_finite], [5, 95])
                if _hi > _lo:
                    _norm = np.clip((_rp_proms - _lo) / (_hi - _lo), 0.0, 1.0)
                    # Floor at 0.35 -- even the weakest accepted beat should
                    # stay visible, just visually de-emphasised, not ghosted
                    # to the point of looking like it isn't there at all.
                    rp_ok_alpha = np.where(_finite, 0.35 + 0.60 * _norm, 0.95)
        d.rp_ok_alpha = rp_ok_alpha
        d._alpha_cache_for = d.rpeaks_ok
        return d.rp_ok_alpha

    def draw_detail_rrhr(self, t_start: float | None = None) -> None:
        """RR interval + instantaneous HR + beat-template Quality, stacked,
        windowed to the current Detection-view range.

        RR/HR are computed straight from rpeaks_ok/fs -- no Core Analysis
        dependency, mirrors draw_detail()'s own data source, so they're live
        the moment Detect Peaks/Preview has run. Quality comes from
        _ensure_beat_corr_cache() -- same live timing, but cached (see that
        method's docstring) since it's real per-beat linear algebra, not
        free arithmetic like RR/HR.
        """
        if "detail_rrhr" not in self.app._slots:
            return
        fs = self.app.signal.fs
        rp = self.app.detection.rpeaks_ok
        if fs is None or rp is None or len(rp) < 2:
            self.app._slots["detail_rrhr"].update(lambda fig: None)
            return

        try:
            win = float(self.app.ent_window.get())
            if not (0 < win < 1e6):
                win = 10.0
        except Exception:
            win = 10.0
        t0 = self.app.ui.nav_pos if t_start is None else t_start
        t1 = t0 + win

        # Full-array RR/HR (cheap -- rp is beat-count sized, not
        # sample-count), associated with the SECOND peak of each pair so a
        # beat whose interval started just before the window edge still
        # shows correctly.
        rr_ms = np.diff(rp) / fs * 1000.0
        rr_t = rp[1:] / fs
        hr_bpm = 60000.0 / rr_ms
        in_view = (rr_t >= t0) & (rr_t <= t1)

        self._ensure_beat_corr_cache()
        d = self.app.detection
        has_quality = d.beat_corr is not None and d.beat_corr_peaks is not None
        if has_quality:
            q_t = d.beat_corr_peaks / fs
            in_view_q = (q_t >= t0) & (q_t <= t1)

        def draw(fig):
            gs = fig.add_gridspec(3, 1, hspace=0.22)
            ax_rr = fig.add_subplot(gs[0])
            ax_hr = fig.add_subplot(gs[1], sharex=ax_rr)
            ax_q  = fig.add_subplot(gs[2], sharex=ax_rr)
            style_axes(ax_rr)
            style_axes(ax_hr)
            style_axes(ax_q)
            ax_rr.plot(rr_t[in_view], rr_ms[in_view], color=PLOT["signal"],
                       lw=1.2, marker=".")
            ax_hr.plot(rr_t[in_view], hr_bpm[in_view], color=CHART["BLUE"],
                       lw=1.2, marker=".")
            if has_quality:
                ax_q.plot(q_t[in_view_q], d.beat_corr[in_view_q], color=CHART["GREEN"],
                          lw=1.2, marker=".")
                # 0.90 matches the "Beats < 0.90 corr." threshold already
                # used by the Statistics panel and the Report tab.
                ax_q.axhline(0.90, color=PLOT["muted"], lw=0.6, ls="--")
            # Three rows of ~15 px: rotated y labels and tick labels overlapped
            # each other. Each row's name and the range of what is in view
            # sit inside it (top left) instead, with no y tick labels.
            def _rng(v, fmt):
                v = np.asarray(v, dtype=float)
                v = v[np.isfinite(v)]
                return f"  {fmt.format(v.min())}–{fmt.format(v.max())}" if len(v) else ""
            q_vals = d.beat_corr[in_view_q] if has_quality else []
            for ax_, name in ((ax_rr, f"RR{_rng(rr_ms[in_view], '{:.0f}')} ms"),
                              (ax_hr, f"HR{_rng(hr_bpm[in_view], '{:.0f}')} bpm"),
                              (ax_q, f"Quality{_rng(q_vals, '{:.2f}')}")):
                ax_.text(0.004, 0.92, name, transform=ax_.transAxes, ha="left", va="top",
                         fontsize=7, color=PLOT["muted"], zorder=8,
                         bbox=dict(boxstyle="round,pad=0.15", fc=PLOT["axes"], ec="none",
                                   alpha=0.8))
                ax_.tick_params(axis="y", left=False, labelleft=False)
            ax_q.set_xlabel("Time (s)", fontsize=7, color=PLOT["muted"])
            ax_rr.tick_params(axis="x", labelbottom=False, labelsize=7)
            ax_hr.tick_params(axis="x", labelbottom=False, labelsize=7)
            ax_q.tick_params(axis="x", labelsize=7)
            ax_rr.set_xlim(t0, t1)
            ax_hr.set_xlim(t0, t1)
            # Centred on the mean of what is in view.
            for ax_, vals in ((ax_rr, rr_ms[in_view]), (ax_hr, hr_bpm[in_view])):
                lim = centered_ylim(vals)
                if lim is not None:
                    ax_.set_ylim(*lim)
            ax_q.set_xlim(t0, t1)

        self.app._slots["detail_rrhr"].update(draw)

    def run_plot_chain(
        self,
        tasks: list,
        on_complete: "Optional[Callable[[], None]]" = None,
        auto_epochs: bool = False,
    ) -> None:
        """Run a list of (label, fn) plot tasks sequentially via after() chain.

        *auto_epochs* starts the epoch computation afterwards, once no other
        async job is running: *on_complete* may itself start one (Analyze's
        run_freq), and a second _start_async is refused while it runs.

        The chain stops, *on_complete* included, once its results are no longer
        the current ones (peak edit, new file, new Analyze): its tasks hold the
        old dict, and would write its numbers back onto the reset views."""
        total = len(tasks)
        chain_results = self.app.analysis.results
        chain_gen = getattr(self.app, "_generation", 0)

        def _stale() -> bool:
            return (self.app.analysis.results is not chain_results
                    or getattr(self.app, "_generation", 0) != chain_gen)

        def _epochs_when_idle(tries: int = 0) -> None:
            if _stale():
                return
            # ~60 s at most, then give up rather than poll forever
            if getattr(self.app, "_async_busy", False) and tries < 300:
                self.app.after(200, lambda: _epochs_when_idle(tries + 1))
                return
            self.app._compute_epochs()

        def _run_next(idx: int) -> None:
            if _stale():
                log.info("Plot chain stopped: its results were replaced or dropped")
                return
            if idx >= total:
                self.app._set_progress(100, "Done")
                if on_complete:
                    on_complete()
                if auto_epochs:
                    self.app.after(200, _epochs_when_idle)
                return
            label, fn = tasks[idx]
            pct = int(100 * (idx + 1) / total)
            self.app._set_progress(pct, f"Rendering {label}…")
            try:
                fn()
            except Exception:
                log.exception("Plot task '%s' failed", label)
            # after_idle, not a fixed after(25, ...): each task's own
            # CanvasSlot.update() already schedules its paint via
            # canvas.draw_idle() (non-blocking), so the 25ms bought nothing
            # but latency -- it stacked to ~225ms on a normal Analyze click
            # (draw_core_results' 5 tasks chaining straight into run_freq's
            # own 4-task chain) and ~280-300ms on export/session-restore's
            # 8-task chain. after_idle still yields back to Tk between tasks
            # (so the progress bar/label keeps updating), just without the
            # artificial tax.
            self.app.after_idle(lambda i=idx + 1: _run_next(i))

        _run_next(0)

    def draw_core_results(
        self,
        on_complete: "Optional[Callable[[], None]]" = None,
        auto_epochs: bool = False,
    ) -> None:
        """Render only the fast core plots (RR, Beat, Poincaré, table views).

        Called immediately after core analysis.  Freq / non-linear / intervals
        are rendered separately when their per-tab buttons are clicked.
        """
        r = self.app.analysis.results
        if r is None:
            return
        results: dict = r  # narrow for type checkers
        # New core results hold no measured intervals: their diagnostic goes.
        self._plot_qtc_rr(results.get("intervals"))
        tasks = [
            ("RR / HR tachogram", lambda: self.plot_rr(results)),
            ("HRV time-domain",   lambda: self.plot_hrv_tables(results)),
            ("Poincaré",          lambda: self.plot_nonlinear(results)),
            ("Beat template",     lambda: self.plot_beat_template(results)),
            ("Metrics",           lambda: self.plot_table_views(results)),
        ]
        self.run_plot_chain(tasks, on_complete=on_complete, auto_epochs=auto_epochs)

    def draw_all_results(
        self,
        on_complete: "Optional[Callable[[], None]]" = None,
        auto_epochs: bool = False,
    ) -> None:
        """Render ALL result plots (used by export and legacy callers)."""
        r = self.app.analysis.results
        if r is None:
            log.warning("_draw_all_results called with no results")
            return
        results: dict = r  # narrow for type checkers
        tasks = [
            ("RR / HR tachogram",     lambda: self.plot_rr(results)),
            ("HRV tables",            lambda: self.plot_hrv_tables(results)),
            ("Poincaré / non-linear", lambda: self.plot_nonlinear(results)),
            ("PSD",                   lambda: self.plot_psd(results)),
            ("ECG intervals",         lambda: self.plot_intervals(results)),
            ("Beat template",         lambda: self.plot_beat_template(results)),
            ("Metrics",               lambda: self.plot_table_views(results)),
        ]
        self.run_plot_chain(tasks, on_complete=on_complete, auto_epochs=auto_epochs)

    def refresh_live_rr(self) -> None:
        """Redraw the HRV tab's RR/HR tachogram + histogram straight from
        the current accepted peaks, without needing a full Core Analysis
        run.

        Mirrors draw_detail_rrhr()'s "no Core Analysis dependency" RR/HR
        computation (rp/fs only, same np.diff(rp)/fs*1000 arithmetic) --
        the Detection tab's own RR/HR/Quality mini-strip already updates
        live on every peak add/remove/threshold change; this brings the
        HRV tab's full tachogram in line instead of it going blank
        ("Click Analyze all to display") until the next Analyze click.
        Deliberately narrow in scope: only RR/HR/the histogram refresh
        this way -- SDNN/RMSSD/frequency-domain/etc. still require
        Analyze, since those are materially more expensive to recompute
        on every single edit. Called from DetectionController.run_detection
        (the one place rpeaks_ok is ever reassigned), deferred via
        after(0, ...) there since run_detection can run on a background
        thread and this does real Tkinter/matplotlib work.
        """
        rp = self.app._windowed_peaks()
        fs = self.app.signal.fs
        if rp is None or fs is None or len(rp) < 3:
            return
        # Same validity rule Analyze will apply (sidebar RR bounds, beats
        # removed by artifact correction as breaks), so an out-of-range
        # interval is already marked as excluded before Analyze.
        rr_lo, rr_hi = self.app.analysis_ctrl.hrv_rr_bounds(quiet=True)
        try:
            ser = rr_interval_series(rp, fs, rr_lo, rr_hi,
                                     breaks=self.app.analysis_ctrl.hrv_breaks(rp))
        except ValueError as exc:
            log.debug("refresh_live_rr: %s", exc)
            return
        self.plot_rr({"rr_df": pd.DataFrame(), "rr_ms": ser["rr_ms"],
                      "rr_valid": ser["valid"], "rr_t_s": ser["t_s"],
                      "hr": {"rr_min_ms": rr_lo, "rr_max_ms": rr_hi}})

    def _plot_rr_all_excluded(self, ts: "pd.DataFrame", r: dict) -> None:
        """plot_rr() when no interval is valid for HRV: every interval as an
        excluded marker, and why, instead of a stale or blank tachogram."""
        t  = ts["Time_s"].to_numpy(dtype=float)
        rr = ts["RR_ms"].to_numpy(dtype=float)
        ok = np.isfinite(rr)
        if not ok.any():
            return
        t, rr = t[ok], rr[ok]
        note = (f"all {len(rr)} RR intervals excluded from HRV "
                f"(bounds {rr_bounds_label(r.get('hr'))}) — widen Max RR "
                f"if the heart rate is genuinely slow")

        def draw_all_excluded(fig):
            ax = fig.add_subplot(111)
            style_axes(ax)
            ax.plot(t, rr, "o", ls="none", ms=3.5, mfc="none", mec=RED, mew=1.0)
            ax.set_ylabel("RR (ms)")
            ax.set_xlabel("Time (s)")
            ax.set_title(f"RR Intervals  ·  {note}", loc="left", fontsize=9)

        def draw_no_histogram(fig):
            ax = fig.add_subplot(111)
            style_axes(ax)
            ax.text(0.5, 0.5, "No valid RR interval", ha="center", va="center",
                    color=PLOT["muted"], transform=ax.transAxes)
            ax.set_axis_off()

        self.app._slots["rr"].update(draw_all_excluded)
        self.app._slots["rr_hist"].update(draw_no_histogram)
        self.app.ui.rr_spike_times = np.array([], dtype=float)
        if self.app.ui.rr_click_cid is not None:   # stale spike list
            try:
                self.app._slots["rr"].canvas.mpl_disconnect(self.app.ui.rr_click_cid)
            except Exception as e:
                log.debug("mpl_disconnect (rr click) failed: %s", e)
            self.app.ui.rr_click_cid = None
        self.app._set_textbox(self.app.txt_rr, f"  {note}")

    def plot_rr(self, r: dict) -> None:
        """Plot RR tachogram, HR trace, and RR distribution histogram.

        Every RR interval is drawn (core.analysis.rr_timeseries): the valid
        ones -- used for HRV -- as the line, the excluded ones (outside the
        RR bounds, or spanning a beat removed by artifact correction) as
        hollow red markers with the line broken around them, so a pause
        stays visible after Analyze instead of being joined over. Mean/SD,
        spike detection and the histogram use the valid intervals only.

        Drastic RR changes are detected and shown as orange/red markers on
        the tachogram.  Clicking any point navigates to that beat in Detection.
        Right-clicking jumps specifically to the nearest spike or excluded
        interval.
        """
        ts = rr_timeseries(r)
        if len(ts) == 0:
            log.warning("_plot_rr: no RR interval — skipping")
            return
        if not ts["valid"].any():
            # e.g. the live (pre-Analyze) view of an anaesthetised mouse
            # slower than Max RR: still show the intervals, all as excluded.
            self._plot_rr_all_excluded(ts, r)
            return

        t_all  = ts["Time_s"].to_numpy(dtype=float)
        rr_all = ts["RR_ms"].to_numpy(dtype=float)
        hr_all = ts["HR_bpm"].to_numpy(dtype=float)
        valid  = ts["valid"].to_numpy(dtype=bool)
        idx_v  = np.flatnonzero(valid)
        t_v, rr_v = t_all[idx_v], rr_all[idx_v]
        excl   = ~valid & np.isfinite(rr_all)
        n_excl = int((~valid).sum())

        # ── Detect drastic RR changes ──────────────────────────────────────
        # A beat is a "spike" if its RR deviates more than spike_thr standard
        # deviations from the local rolling median (window = 15 beats).
        # Valid intervals only; the consecutive-jump test only compares two
        # ADJACENT valid intervals, never across an excluded one.
        spike_thr  = 2.5   # SD threshold
        spike_idx  = np.array([], dtype=int)
        spike_t    = np.array([], dtype=float)
        spike_rr   = np.array([], dtype=float)
        spike_mag  = np.array([], dtype=float)  # delta-RR in ms

        if len(rr_v) >= 10:
            # Rolling median via scipy — O(n·log(w)) au lieu de O(n·w)
            from scipy.ndimage import median_filter as _median_filter
            win = min(15, len(rr_v) // 2)
            roll_med = _median_filter(rr_v.astype(float), size=win, mode="nearest")
            delta = rr_v - roll_med
            # Also flag beats where consecutive delta-RR is extreme
            prev_adjacent = np.r_[False, valid[:-1]][idx_v]
            drr_padded = np.where(prev_adjacent,
                                  rr_all[idx_v] - rr_all[np.maximum(idx_v - 1, 0)], 0.0)
            rr_sd = max(float(rr_v.std()), 1.0)
            # Spike = large deviation from local median OR large consecutive jump
            spike_mask = (np.abs(delta) > spike_thr * rr_sd) | \
                         (np.abs(drr_padded) > spike_thr * rr_sd * 1.2)
            spike_idx = np.where(spike_mask)[0]
            if len(spike_idx):
                spike_t   = t_v[spike_idx]
                spike_rr  = rr_v[spike_idx]
                spike_mag = delta[spike_idx]

        # Downsample for display -- excluded intervals are NaN in the line
        # arrays so the line breaks there (the gap-preserving decimation
        # keeps those breaks on long recordings).
        t_ds,    rr_ds = downsample_xy_for_display(t_all, np.where(valid, rr_all, np.nan))
        t_ds_hr, hr_ds = downsample_xy_for_display(t_all, np.where(valid, hr_all, np.nan))
        rr_mean = float(rr_v.mean())
        hr_mean = mean_hr_bpm(rr_v)          # 60000 / mean NN (app-wide)
        rr_sd_v = float(rr_v.std())

        # Both axes centred on their mean (the dashed line), wide enough for
        # every valid value. Excluded intervals: hollow red markers at their
        # true value, except those outside that range (a detection dropout
        # of several seconds, a 0-ms duplicate), drawn at its edge so they
        # cannot squash the valid trace into a line.
        rr_lim = centered_ylim(rr_v, rr_mean)
        hr_lim = centered_ylim(60_000.0 / rr_v, hr_mean)
        ex_lo, ex_hi = rr_lim
        t_ex      = t_all[excl]
        rr_ex_raw = rr_all[excl]
        rr_ex     = np.clip(rr_ex_raw, ex_lo, ex_hi)
        hr_ex     = np.clip(60_000.0 / np.clip(rr_ex_raw, 1.0, None), *hr_lim)
        n_off     = int(((rr_ex_raw > ex_hi) | (rr_ex_raw < ex_lo)).sum())
        ex_label  = f"excluded ({n_excl})"
        if n_off:
            ex_label += f" · {n_off} off-scale at edge"
        # BLUE_MID/ORANGE_DARK match the right-panel STATISTICS accents for
        # "RR Intervals" and "Heart Rate" respectively (app.py) -- these were
        # a hardcoded, non-theme-adaptive green that didn't match either.
        c_rr, c_hr = CHART["BLUE_MID"], CHART["ORANGE_DARK"]
        n_spikes   = len(spike_idx)
        # Snapshot once -- draw_tachogram is a closure re-invoked on every
        # redraw (annotations, theme rebuilds, ...), and the toggle button
        # calls back into this same plot_rr(), so no live-attribute read is
        # needed inside the closure itself.
        show_markers = self.app.ui.show_spike_markers

        # Spike colours: orange = moderate, red = severe
        def _spike_color(mag: float) -> str:
            return RED if abs(mag) > 3.5 * rr_sd_v else AMBER

        def draw_tachogram(fig):
            axes = fig.subplots(2, 1, sharex=True)
            for ax in axes:
                style_axes(ax)

            # ── RR tachogram ────────────────────────────────────
            axes[0].plot(t_ds, rr_ds, color=c_rr, lw=0.8, zorder=2)
            axes[0].axhline(rr_mean, color=c_rr, ls="--", lw=0.9, alpha=0.5, zorder=1)
            if len(t_ex):
                axes[0].plot(t_ex, rr_ex, "o", ls="none", ms=4.5, mfc="none",
                             mec=RED, mew=1.1, zorder=6, label=ex_label)
                axes[0].legend(loc="upper right", fontsize=7, framealpha=0,
                               labelcolor=PLOT.get("text", GRAY_LIGHT))

            # ±1 SD reference band
            axes[0].axhspan(rr_mean - rr_sd_v, rr_mean + rr_sd_v,
                            alpha=0.06, color=c_rr, zorder=0)

            if show_markers:
                axes[0].axhline(rr_mean + spike_thr * rr_sd_v,
                                color=AMBER, lw=0.6, ls=":", alpha=0.5, zorder=1)
                axes[0].axhline(rr_mean - spike_thr * rr_sd_v,
                                color=AMBER, lw=0.6, ls=":", alpha=0.5, zorder=1)

                # Spike markers
                if len(spike_t):
                    for st, sr, sm in zip(spike_t, spike_rr, spike_mag):
                        col = _spike_color(sm)
                        axes[0].scatter([st], [sr], s=55, color=col,
                                        marker="^" if sm < 0 else "v",
                                        zorder=5, edgecolors="white",
                                        linewidths=0.6, alpha=0.9)

            spike_note = (f"  ·  {n_spikes} spike{'s' if n_spikes != 1 else ''} detected"
                          if show_markers and n_spikes else "")
            axes[0].set_ylim(*rr_lim)
            axes[0].set_ylabel("RR (ms)")
            axes[0].set_title(
                f"RR Intervals  ·  mean {rr_mean:.1f} ms  ·  SD {rr_sd_v:.1f} ms{spike_note}",
                loc="left", fontsize=9)
            # The mouse hints live behind the card's "?" (and mean nothing
            # in an exported figure): no right-hand title.
            axes[0].tick_params(labelbottom=False)

            # ── HR trace ────────────────────────────────────────
            axes[1].plot(t_ds_hr, hr_ds, color=c_hr, lw=0.8, zorder=2)
            axes[1].axhline(hr_mean, color=c_hr, ls="--", lw=0.9, alpha=0.5, zorder=1)
            if len(t_ex):
                axes[1].plot(t_ex, hr_ex, "o", ls="none", ms=4.0, mfc="none",
                             mec=RED, mew=1.0, zorder=6)

            # Mirror spikes on HR axis
            if show_markers and len(spike_t):
                spike_hr = 60_000.0 / np.clip(spike_rr, 1, None)
                for st, shr, sm in zip(spike_t, spike_hr, spike_mag):
                    col = _spike_color(sm)
                    axes[1].scatter([st], [shr], s=45, color=col,
                                    marker="^" if sm < 0 else "v",
                                    zorder=5, edgecolors="white",
                                    linewidths=0.6, alpha=0.9)

            axes[1].set_ylim(*hr_lim)
            axes[1].set_ylabel("HR (bpm)")
            # The marker legend (▲ ▼, amber / red) is the hint line under the
            # card (tab_hrv): written here too, it said it twice.
            axes[1].set_xlabel("Time (s)")
            axes[1].set_title(f"Instantaneous HR  ·  mean {hr_mean:.0f} bpm",
                              loc="left", fontsize=9)

        # Capture annotations for closure
        _anns = list(self.app.analysis.annotations)
        _draw_fn_orig = draw_tachogram

        def draw_tachogram_annotated(fig):
            _draw_fn_orig(fig)
            axs = fig.axes
            if not axs or not _anns:
                return
            ax = axs[0]          # RR axis
            ax2 = axs[1] if len(axs) > 1 else None
            for ann in _anns:
                col = ann.get("color", ORANGE_DARK)
                lbl = ann.get("label", "")
                ts, te = ann["t_start"], ann["t_end"]
                for _ax in ([ax] if ax2 is None else [ax, ax2]):
                    _ax.axvspan(ts, te, alpha=0.10, color=col, zorder=0)
                    _ax.axvline(ts, color=col, lw=1.2, ls="-", alpha=0.8, zorder=6)
                    _ax.axvline(te, color=col, lw=0.7, ls="--", alpha=0.5, zorder=6)
                if lbl:
                    ylo, yhi = ax.get_ylim()
                    ax.text((ts + te) / 2, yhi, lbl,
                            ha="center", va="top", fontsize=7, color=col,
                            fontweight="bold", zorder=8,
                            bbox=dict(boxstyle="round,pad=0.15",
                                      fc=PLOT.get("bg","#1A1A2E"), ec=col,
                                      alpha=0.8, lw=0.6))

        self.app._slots["rr"].update(draw_tachogram_annotated)

        # ── Wire click-to-navigate ─────────────────────────────────────────
        if self.app.ui.rr_click_cid is not None:
            try:
                self.app._slots["rr"].canvas.mpl_disconnect(self.app.ui.rr_click_cid)
            except Exception as e:
                log.debug("mpl_disconnect (rr click) failed: %s", e)

        # Store spike times -- and the excluded intervals, equally worth a
        # look (a pause, a missed beat) -- for right-click navigation, and
        # on app.ui so the Detection nav bar's prev/next-spike stepper
        # (app.py) can walk the same list without recomputing it.
        _spike_times = np.sort(np.concatenate([spike_t, t_ex])).astype(float)
        _excl_times  = set(np.round(t_ex, 6).tolist())
        self.app.ui.rr_spike_times = _spike_times

        def _on_rr_click(event):
            if event.xdata is None or event.inaxes is None:
                return
            t_clicked = float(event.xdata)

            if event.button == 3 and len(_spike_times):
                # Right-click: jump to the nearest spike / excluded interval
                dists = np.abs(_spike_times - t_clicked)
                nearest_spike_t = float(_spike_times[int(np.argmin(dists))])
                t_nav = nearest_spike_t
                what = ("excluded RR" if round(nearest_spike_t, 6) in _excl_times
                        else "spike")
                spike_info = f"{what} at {nearest_spike_t:.3f} s"
            elif event.button == 1:
                # Left-click: navigate to clicked time
                t_nav = t_clicked
                spike_info = None
            else:
                return

            if self.app.signal.time is not None:
                sig_dur = float(self.app.signal.time[-1])
                try:
                    win = float(self.app.ent_window.get())  # type: ignore[union-attr]
                except Exception:
                    win = 2.0
                self.app.ui.nav_pos = max(0.0, min(t_nav - win / 2, sig_dur - win))
            self.app._sync_nav_pos_entry()
            try:
                self.app.tabs.set(TAB_DETECTION)
            except Exception as e:
                log.debug("tabs.set Detection failed: %s", e)
            self.app._draw_detail()
            if spike_info:
                self.app._set_status(f"Navigation → {spike_info}", AMBER)

        self.app.ui.rr_click_cid = self.app._slots["rr"].canvas.mpl_connect(
            "button_press_event", _on_rr_click)
        # Statistics of the valid intervals (the ones HRV used), plus how
        # many were excluded.
        _rr_desc = pd.Series(rr_v).describe()
        _rr_desc["excluded"] = float(n_excl)
        _rr_tsv  = "Metric\tRR_ms\n" + "\n".join(
            f"{k}\t{v:.5g}" for k, v in _rr_desc.items())
        self.app._set_textbox(self.app.txt_rr,
            "\n".join(f"  {k:<14} {v:>10.2f}" for k, v in _rr_desc.items()),
            tsv=_rr_tsv)

        # Valid intervals only (already inside the RR bounds the analysis
        # used); the clip only guards results from older sessions.
        _hr_b = r.get("hr") or {}
        rr_clipped = np.clip(
            rr_v,
            float(_hr_b.get("rr_min_ms", MouseECG.RR_MIN_MS)),
            recorded_rr_max(_hr_b))
        hist_title = ("RR Distribution" if not n_excl else
                      f"RR Distribution  ·  valid only — {n_excl} excluded")

        # HRV Triangular Index / TINN -- already computed by nk.hrv_time()
        # and shown as bare numbers in the Time Domain table, with no visual
        # QC element (both are geometric measures of THIS histogram's shape,
        # so a histogram is exactly where they belong).
        hti = tinn = None
        _rt = r.get("hrv_time")
        if _rt is not None and not _rt.empty:
            try:
                hti = float(_rt["HRV_HTI"].values[0])
            except Exception:
                hti = None
            try:
                tinn = float(_rt["HRV_TINN"].values[0])
            except Exception:
                tinn = None

        def draw_histogram(fig):
            ax = fig.add_subplot(111)
            style_axes(ax)
            ax.hist(rr_clipped, bins=50, color=c_rr, alpha=0.7,
                    edgecolor="white", lw=0.3)
            ax.set_xlabel("RR (ms)")
            ax.set_ylabel("Count")
            ax.set_title(hist_title, loc="left")
            # A fixed 1 ms tick spacing only looks reasonable for a narrow RR
            # range (e.g. a quiet anesthetized recording). Any recording with
            # real variability -- an awake mouse, or one containing a
            # bradycardic/pause episode -- can span 100+ ms, which crams 100+
            # overlapping tick labels onto the axis. MaxNLocator adapts the
            # tick count to whatever range this recording actually has.
            ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(nbins=10))

            # Triangular-index fit overlay -- uses NeuroKit2's own bin width
            # ((1/128) s = 7.8125 ms) so the mode/height match HRV_HTI/
            # HRV_TINN exactly rather than this panel's 50-bin display
            # histogram. The baseline is drawn split symmetrically around
            # the histogram mode rather than re-running NeuroKit2's
            # asymmetric least-squares N/M search a second time purely for
            # this QC overlay -- an honest illustration of TINN's width, not
            # a pixel-exact reproduction of its fit.
            if hti and np.isfinite(hti) and hti > 0 and len(rr_clipped) > 3:
                binsize = (1.0 / 128.0) * 1000.0
                edges = np.arange(0, np.nanmax(rr_clipped) + binsize, binsize)
                counts, edges = np.histogram(rr_clipped, bins=edges)
                if len(counts) and counts.max() > 0:
                    x_mode = float(edges[int(np.argmax(counts))])
                    y_peak = float(counts.max())
                    half = (tinn / 2.0) if (tinn and np.isfinite(tinn) and tinn > 0) else binsize
                    ax.plot([x_mode - half, x_mode, x_mode + half], [0, y_peak, 0],
                            color=RED, lw=1.3, ls="--", alpha=0.8, zorder=5)
                    label = f"HTI {hti:.2f}"
                    if tinn and np.isfinite(tinn):
                        label += f"  ·  TINN {tinn:.1f} ms"
                    ax.text(0.98, 0.95, label, ha="right", va="top", fontsize=8,
                            color=RED, transform=ax.transAxes,
                            bbox=dict(boxstyle="round,pad=0.2",
                                      fc=PLOT["axes"], ec="none", alpha=0.8))

        self.app._slots["rr_hist"].update(draw_histogram)

    # Display (label, unit) for the metrics researchers actually read off
    # this table -- bare NeuroKit column names carry no unit and don't say
    # which of ms/%/ratio a given row is. pNN50/pNN20 are flagged "(human)"
    # because their fixed thresholds (50 ms / 20 ms) are calibrated to human
    # RR intervals, not the ~120 ms mouse RR this app is built for -- pNN6
    # is the mouse-equivalent metric NeuroKit doesn't compute by default,
    # which is why this app adds it as its own column alongside them.
    _TD_DISPLAY = {
        "MeanNN":  ("Mean RR", "ms"),
        "SDNN":    ("SDNN", "ms"),
        "RMSSD":   ("RMSSD", "ms"),
        "SDSD":    ("SD of successive diffs", "ms"),
        "CVNN":    ("CV of RR (SDNN/mean)", ""),
        "CVSD":    ("CV of successive diffs", ""),
        "MedianNN":("Median RR", "ms"),
        "MadNN":   ("Median abs. deviation", "ms"),
        "MCVNN":   ("Median CV of RR", ""),
        "IQRNN":   ("Interquartile range", "ms"),
        "SDRMSSD": ("SDNN / RMSSD", ""),
        "Prc20NN": ("20th percentile RR", "ms"),
        "Prc80NN": ("80th percentile RR", "ms"),
        "pNN50":   ("% RR diff. > 50 ms (human)", "%"),
        "pNN20":   ("% RR diff. > 20 ms (human)", "%"),
        "pNN6":    ("% RR diff. > 6 ms (mouse)", "%"),
        "MinNN":   ("Min RR", "ms"),
        "MaxNN":   ("Max RR", "ms"),
        "HTI":     ("Triangular index", ""),
        "TINN":    ("Triangular interpolation", "ms"),
    }

    def plot_hrv_tables(self, r: dict) -> None:
        """Populate time-domain and frequency-domain HRV text boxes."""
        td_df = r["hrv_time"]
        if td_df is None or td_df.empty:
            self.app._set_textbox(self.app.txt_td, "  (not computed)")
        else:
            td_lines: list[str] = [
                "  Mouse-specific: read pNN6, not pNN50/pNN20 (human RR thresholds)",
            ]
            n_excl, _ = self._rr_exclusion(r)
            if n_excl:
                # Bounds actually used (hr); older results lacking the counts
                # fall back to the recomputed mask's count and the defaults.
                excl_src = dict(r.get("hr") or {})
                excl_src.setdefault("n_excluded", n_excl)
                td_lines.append(f"  {rr_exclusion_text(excl_src)} — not bridged")
            td_lines.append("")
            for col in td_df.columns:
                try:
                    v = float(td_df[col].values[0])
                    if not np.isfinite(v):
                        continue
                except Exception as exc:
                    log.debug("_plot_hrv_tables td skip '%s': %s", col, exc)
                    continue
                name = col.replace("HRV_", "")
                label, unit = self._TD_DISPLAY.get(name, (name, ""))
                disp = f"{label} ({unit})" if unit else label
                fmt = f"{v:.1f}" if abs(v) >= 100 else f"{v:.3f}" if abs(v) >= 1 else f"{v:.5f}"
                dots = "·" * max(2, 34 - len(disp))
                td_lines.append(f"  {disp} {dots}  {fmt:>10}")
            self.app._set_textbox(
                self.app.txt_td, "\n".join(td_lines) or "  (no finite values)",
                tsv=self.app._df_to_tsv(td_df))

        fd_df = r["hrv_freq"]
        if fd_df is None or fd_df.empty:
            withheld = getattr(fd_df, "attrs", {}).get("withheld_reason") if fd_df is not None else None
            self.app._set_textbox(
                self.app.txt_fd,
                f"  Spectrum withheld — {withheld}" if withheld else "  (not computed)")
            return

        lines: list[str] = []
        # An older session's nk.hrv_frequency table: arbitrary-unit powers,
        # LFn = LF / TP. Said first, and labelled as such below.
        legacy = hrv_freq_is_legacy(r)
        if legacy:
            lines += ["  " + ln for ln in textwrap.wrap("⚠ " + LEGACY_SPECTRAL_TEXT, 60)] + [""]
        pw_unit = "a.u." if legacy else "ms²"
        for col in fd_df.columns:
            try:
                v    = float(fd_df[col].values[0])
                name = col.replace("HRV_", "")
                if not np.isfinite(v):
                    continue
                if name in ("LFn", "HFn") and legacy:
                    lines.append(f"  {name[:2] + ' (% of TP)':<26} {v * 100:>10.1f} %")
                elif name in ("LFn", "HFn"):
                    # Task Force normalised units: LF or HF / (LF + HF).
                    lines.append(f"  {name[:2] + ' (n.u.)':<26} {v * 100:>10.1f} %")
                elif name in ("LF", "HF", "VLF", "ULF", "VHF", "TP"):
                    # Absolute band power (ms²) of the spectrum on the PSD
                    # panel -- not a fraction of anything.
                    lines.append(f"  {name + f' power ({pw_unit})':<26} {v:>10.3f}")
                elif name == "LFHF":
                    lines.append(f"  {'LF/HF ratio':<26} {v:>10.3f}")
                elif name in ("LFpeak", "HFpeak"):
                    lines.append(f"  {name[:2] + ' peak (Hz)':<26} {v:>10.3f}")
                elif name == "LnHF":
                    lines.append(f"  {f'ln HF (ln {pw_unit})':<26} {v:>10.3f}")
                else:
                    lines.append(f"  {name:<26} {v:>10.4f}")
            except Exception as exc:
                log.debug("_plot_hrv_tables fd skip '%s': %s", col, exc)

        # Build TSV alongside the display text
        _fd_tsv_rows = ["Metric\tValue"]
        for col in fd_df.columns:
            try:
                v = float(fd_df[col].values[0])
                if np.isfinite(v):
                    _fd_tsv_rows.append(f"{col.replace('HRV_', '')}\t{v:.6g}")
            except (TypeError, ValueError) as _tsv_exc:
                log.debug("_plot_hrv_tables TSV: skip col %s: %s", col, _tsv_exc)
        _fd_tsv = "\n".join(_fd_tsv_rows)
        self.app._set_textbox(self.app.txt_fd, "\n".join(lines) if lines else "  (not computed)",
                          tsv=_fd_tsv if len(_fd_tsv_rows) > 1 else None)

    def psd_for_display(self, r: dict) -> "dict":
        """The spectrum the PSD panel draws, with the band metrics read off it.

        Normally the spectrum analyse_hrv_freq() stored in
        ``hrv_freq.attrs`` -- the very curve its VLF/LF/HF/LF-HF numbers were
        integrated from, so plot and numbers cannot disagree. Before the
        frequency HRV was run (or for a result from an older version that
        did not store it) the same ``hrv_spectrum`` is computed here from
        the valid RR intervals, and its band metrics are shown instead.

        Returns {"withheld": str|None, "freqs", "psd", "metrics", "bands",
        "n_points", "df_hz", "stored": bool, "stale_numbers": bool}."""
        fd = r.get("hrv_freq")
        attrs = getattr(fd, "attrs", {}) if fd is not None else {}
        bands = attrs.get("bands") or [list(MouseECG.VLF), list(MouseECG.LF),
                                        list(MouseECG.HF)]
        bands = [tuple(float(x) for x in b) for b in bands]
        out: dict = {"withheld": None, "freqs": None, "psd": None, "metrics": {},
                     "bands": bands, "n_points": 0, "df_hz": float("nan"),
                     "stored": False, "stale_numbers": False}
        withheld = hrv_freq_withheld_reason(r)
        if withheld:
            out["withheld"] = "Spectrum withheld\n" + withheld.replace(" — ", "\n")
            return out
        if attrs.get("psd_freqs") is not None and attrs.get("psd_power") is not None:
            freqs = np.asarray(attrs["psd_freqs"], dtype=float)
            psd   = np.asarray(attrs["psd_power"], dtype=float)
            out.update(freqs=freqs, psd=psd, stored=True,
                       n_points=int(attrs.get("psd_n_points", 0) or 0),
                       df_hz=float(freqs[1] - freqs[0]) if len(freqs) > 1 else float("nan"))
            out["metrics"] = {c: float(fd[c].values[0]) for c in fd.columns
                              if c.startswith("HRV_")}
            return out
        # Not computed yet (or an older result): same estimator, on the fly.
        rdf = r.get("rr_df")
        if rdf is not None and not rdf.empty and {"Time_s", "RR_ms"} <= set(rdf.columns):
            # analyse_core's rr_df: valid intervals with their end times
            ts    = np.asarray(rdf["Time_s"].values, dtype=float)
            rr_ms = np.asarray(rdf["RR_ms"].values, dtype=float)
        else:
            rr_all = np.asarray(r["rr_ms"], dtype=float)
            valid  = self._rr_valid(r)
            ts     = (np.cumsum(rr_all) / 1000.0)[valid]   # cumsum over ALL = true times
            rr_ms  = rr_all[valid]
        if len(rr_ms) < MIN_BEATS_SPECTRAL:
            log.warning("_plot_psd: too few valid RR intervals (%d, need ≥ %d)",
                        len(rr_ms), MIN_BEATS_SPECTRAL)
            out["withheld"] = (f"Spectral HRV requires ≥ {MIN_BEATS_SPECTRAL} valid RR "
                               f"intervals\n(recording has {len(rr_ms)})")
            return out
        if r.get("rr_ms") is not None:
            # Same rule as analyse_hrv_freq: cut at long excluded runs.
            rr_all = np.asarray(r["rr_ms"], dtype=float)
            t_all = r.get("rr_t_s")
            t_all = (np.asarray(t_all, dtype=float) if t_all is not None
                     and len(t_all) == len(rr_all) else np.cumsum(rr_all) / 1000.0)
            spec, reason = hrv_spectrum_gapped(rr_all, self._rr_valid(r), t_all,
                                               min_valid=MIN_BEATS_SPECTRAL)
            if spec is None:
                log.warning("_plot_psd: spectrum withheld — %s", reason)
                out["withheld"] = "Spectrum withheld\n" + str(reason).replace(" — ", "\n")
                return out
        else:
            spec = hrv_spectrum(rr_ms, ts)
        if spec is None:
            out["withheld"] = "RR series too short for a spectrum"
            return out
        out.update(freqs=spec["freqs"], psd=spec["psd"], n_points=spec["n_points"],
                   df_hz=spec["df_hz"],
                   metrics=spectral_band_metrics(spec, *bands),
                   stale_numbers=fd is not None and not fd.empty)
        return out

    def plot_psd(self, r: dict) -> None:
        """Welch PSD with mouse-specific VLF / LF / HF band shading.

        Draws ``psd_for_display``: the spectrum analyse_hrv_freq()
        integrated into the VLF/LF/HF powers and LF/HF numbers shown in the
        tables, KPIs and exports (core ``hrv_spectrum``: valid RR intervals
        cubic-spline resampled at 20 Hz on their true times, Welch with a
        Hann window, 75 % overlap, ≈0.02 Hz resolution). The shaded areas
        are exactly the bins integrated into each band (``band_mask``) and
        the legend values are those band powers (ms²) and n.u.

        The spectrum is WITHHELD (panel shows why) under the same rule as
        analyse_hrv_freq (core.analysis.spectral_withheld_reason): a run
        of excluded intervals longer than MouseECG.SPECTRAL_MAX_GAP_S, or
        excluded time above MouseECG.SPECTRAL_MAX_EXCLUDED_FRAC of the
        span -- the spline would otherwise invent RR values across it.
        """
        disp = self.psd_for_display(r)
        if disp["withheld"]:
            def draw_warn(fig, _msg=disp["withheld"]):
                ax = fig.add_subplot(111)
                style_axes(ax)
                ax.text(0.5, 0.5, _msg,
                        ha="center", va="center", color=PLOT["muted"],
                        transform=ax.transAxes, fontsize=11)
                ax.set_axis_off()
            self.app._slots["psd"].update(draw_warn)
            return
        try:
            freqs, psd = disp["freqs"], disp["psd"]
            met = disp["metrics"]
            (vlf, lf, hf) = disp["bands"]

            def _num(key: str) -> float:
                v = met.get(key, float("nan"))
                return float(v) if v is not None else float("nan")

            # Respiration-rate estimate: the HF-band peak of this spectrum
            # (HRV_HFpeak), breaths/min = Hz * 60 -- HF is labelled
            # "respiratory" (respiratory sinus arrhythmia).
            hf_peak_hz = _num("HRV_HFpeak")
            hf_peak_hz = hf_peak_hz if np.isfinite(hf_peak_hz) else None
            hf_mask = band_mask(freqs, hf)

            # format_metric: the same text as the KPI cards and the metric table.
            def _pw(key: str) -> str:
                return f"{format_metric('hrv_freq.' + key, _num(key))} ms²"

            def _nu(key: str) -> str:
                v = _num(key)
                return (f", {format_metric('hrv_freq.' + key, v)} n.u."
                        if np.isfinite(v) else "")

            resp = (f", resp. ≈{hf_peak_hz * 60:.0f}/min" if hf_peak_hz is not None
                    else ", respiratory")
            bands = [
                (vlf, f"VLF  {vlf[0]:g}–{vlf[1]:g} Hz  ({_pw('HRV_VLF')})", CHART["BLUE_DARK"]),
                (lf,  f"LF   {lf[0]:g}–{lf[1]:g} Hz  ({_pw('HRV_LF')}{_nu('HRV_LFn')}, "
                      f"baroreflex)", CHART["PURPLE"]),
                (hf,  f"HF   {hf[0]:g}–{hf[1]:g} Hz  ({_pw('HRV_HF')}{_nu('HRV_HFn')}{resp})",
                 CHART["GREEN_DARK"]),
            ]
            lfhf = _num("HRV_LFHF")
            df = disp["df_hz"]
            n_pts = disp["n_points"]
            stale = disp["stale_numbers"]

            # Band colours (BLUE_DARK/PURPLE/GREEN_DARK) are lightened for
            # dark mode by theme.py's _adapt_for_mode(); at a fixed alpha
            # that lighter fill reads as pastel on light but noticeably more
            # saturated against the dark axes background, so tone it down to
            # match how the light-mode fill reads.
            band_alpha = 0.24 if THEME.is_dark else 0.35

            def draw_psd(fig):
                ax = fig.add_subplot(111)
                style_axes(ax)
                ax.semilogy(freqs, psd, color=PLOT["muted"], lw=1.0, zorder=3)
                for band, legend_label, color in bands:
                    m = band_mask(freqs, band)
                    ax.fill_between(freqs, psd, where=m, alpha=band_alpha, color=color,
                                    label=legend_label, zorder=2)
                    # Vertical band boundary lines
                    for boundary in band:
                        if 0 < boundary < MouseECG.PSD_XLIM:
                            ax.axvline(boundary, color=color, lw=0.8, ls=":",
                                       alpha=0.6, zorder=1)
                if hf_peak_hz is not None and hf_mask.any():
                    ax.plot(hf_peak_hz, float(psd[hf_mask].max()),
                            marker="v", ms=7, color=CHART["GREEN_DARK"], zorder=5)
                ax.set_xlabel("Frequency (Hz)")
                ax.set_ylabel("PSD (ms²/Hz)")
                ax.set_xlim(0, MouseECG.PSD_XLIM)
                # The page's half-width card: a smaller title keeps LF/HF on it,
                # and the falling spectrum leaves the lower left free.
                narrow = fig.get_figwidth() < _NARROW_FIG_IN
                if narrow:
                    ax.legend(loc="lower left", fontsize=7, framealpha=0.85,
                              facecolor=PLOT["axes"], edgecolor="none")
                else:
                    ax.legend(framealpha=0, loc="upper right", fontsize=9)
                lfhf_txt = (f"  ·  LF/HF {format_metric('hrv_freq.HRV_LFHF', lfhf)}"
                            if np.isfinite(lfhf) else "")
                stale_txt = ("  ·  older result: re-run Frequency HRV for matching numbers"
                             if stale else "")
                ax.set_title(
                    f"Power spectral density  (Welch · Δf={df:.3f} Hz · "
                    f"n={n_pts} pts){lfhf_txt}{stale_txt}",
                    loc="left", **({"fontsize": 8} if narrow else {}),
                )

            self.app._slots["psd"].update(draw_psd)
        except Exception as exc:
            log.warning("_plot_psd failed: %s", exc)

    def plot_nonlinear(self, r: dict) -> None:
        """Poincaré plot and non-linear HRV metric table."""
        self.app._set_textbox(
            self.app.txt_nl,
            self.app._df_to_text(r["hrv_nonlin"], display_map=self.app._NL_DISPLAY),
            tsv=self.app._df_to_tsv(r["hrv_nonlin"]))

        rr_ms = np.asarray(r["rr_ms"], dtype=float)
        valid = self._rr_valid(r)
        # Successive VALID pairs only -- same pairs nk.hrv_nonlinear() used
        # for SD1/SD2: a pair straddling an excluded interval (e.g. a pause)
        # is dropped rather than plotted as an outlier point.
        rr_a, rr_b = successive_valid_pairs(rr_ms, valid)
        if len(rr_a) < 1:
            return
        rr_v = rr_ms[valid]

        nl   = r["hrv_nonlin"]
        # format_metric: the same text as the KPI cards and the metric table.
        sd1  = format_metric("hrv_nonlin.HRV_SD1", _first_value(nl, "HRV_SD1"))
        sd2  = format_metric("hrv_nonlin.HRV_SD2", _first_value(nl, "HRV_SD2"))
        # SD1/SD2 use every valid pair of the window (poincare_sd1_sd2), the
        # same cloud as the scatter below. Only a result from an older
        # version (everything on the first 1000 beats) is flagged; the MSE
        # curve may come from the capped entropy block (noted on its title).
        trunc_note = ""
        attrs = getattr(nl, "attrs", {})
        if attrs.get("truncated"):
            trunc_note = (f"  ·  SD1/SD2 from first {attrs['n_beats_used']:,} beats "
                          f"(older analysis)")
        mse_note = ""
        if attrs.get("entropy_capped"):
            mse_note = (f"  ·  {int(attrs.get('entropy_n_rr', 0)):,} RR, "
                        f"{float(attrs.get('entropy_t_start_s', 0.0)):.0f}–"
                        f"{float(attrs.get('entropy_t_end_s', 0.0)):.0f} s")

        # Ellipse geometry: centred on the plotted series' own mean RR;
        # SD1 = semi-minor axis (perpendicular to the identity line --
        # short-term/beat-to-beat spread), SD2 = semi-major axis (along the
        # identity line -- longer-term spread). Standard Poincaré-ellipse
        # convention; previously SD1/SD2 were only printed as title text
        # with no visual link to the scatter they describe.
        try:
            sd1_f = float(nl["HRV_SD1"].values[0])
            sd2_f = float(nl["HRV_SD2"].values[0])
            have_ellipse = np.isfinite(sd1_f) and np.isfinite(sd2_f)
        except Exception as exc:
            log.debug("_plot_nonlinear: SD1/SD2 ellipse skipped: %s", exc)
            have_ellipse = False
        center = float(rr_v.mean())

        lim  = [float(min(rr_a.min(), rr_b.min())) - 20,
                float(max(rr_a.max(), rr_b.max())) + 20]

        mse_scales = attrs.get("mse_scales") or []
        mse_values = attrs.get("mse_values") or []
        mse_point  = attrs.get("mse_point_estimate")
        have_mse   = bool(mse_scales) and bool(mse_values)

        def draw_poincare(fig):
            from matplotlib.gridspec import GridSpec
            # Same reason as draw_intervals()/draw_rr_timeline(): CanvasSlot's
            # constrained_layout would override explicit row-height margins.
            try:
                fig.set_layout_engine(None)
            except Exception as exc:
                log.debug("draw_poincare: set_layout_engine(None) failed: %s", exc)
            wide = fig.get_figwidth() >= 2.0 * fig.get_figheight()
            if wide:
                # The page's full-width card: the Poincaré diagram (about
                # square) on the left, the entropy curve on the right.
                gs = GridSpec(1, 2, figure=fig, width_ratios=[1, 2.2], wspace=0.18,
                              left=0.06, right=0.985, top=0.92, bottom=0.13)
                mse_cell = gs[0, 1]
            elif fig.get_figheight() < _SHORT_FIG_IN:
                # A short stacked figure: room for the axis label between the plots.
                gs = GridSpec(2, 1, figure=fig, height_ratios=[5, 2], hspace=0.62,
                              left=0.13, right=0.96, top=0.93, bottom=0.11)
                mse_cell = gs[1, 0]
            else:
                gs = GridSpec(2, 1, figure=fig, height_ratios=[5, 2], hspace=0.35,
                             left=0.13, right=0.96, top=0.93, bottom=0.09)
                mse_cell = gs[1, 0]
            ax = fig.add_subplot(gs[0, 0])
            style_axes(ax)
            # RR on the 1 ms sampling grid stack on a few spots: spread them by
            # ±half a step for display only (SD1/SD2 and the ellipse unchanged).
            from ecg.ui.poincare_figure import jitter_for_display
            jx, jy, step = jitter_for_display(rr_a, rr_b)
            ax.scatter(jx, jy, s=3, alpha=0.25, color=CHART["BLUE"], rasterized=True)
            if step:
                ax.text(0.99, 0.01, f"points jittered ±{step / 2:.2g} ms (sampling grid)",
                        transform=ax.transAxes, ha="right", va="bottom", fontsize=7,
                        color=PLOT["muted"])
            ax.plot(lim, lim, color=BORDER2, lw=1, ls="--", alpha=0.7)
            if have_ellipse:
                ax.add_patch(matplotlib.patches.Ellipse(
                    (center, center), width=2 * sd2_f, height=2 * sd1_f,
                    angle=45, facecolor="none", edgecolor=RED, lw=1.5,
                    alpha=0.8, zorder=4))
            ax.set_xlim(lim)
            ax.set_ylim(lim)
            if wide:
                # Its own cell: an exactly square box keeps the ellipse at 45°.
                ax.set_aspect("equal", adjustable="box")
            # Stacked: don't use set_aspect("equal") — it creates dead whitespace when
            # the container isn't square. Force equal axes via xlim/ylim instead.
            ax.set_xlabel(r"$RR_n$ (ms)")
            ax.set_ylabel(r"$RR_{n+1}$ (ms)")
            ax.set_title(f"Poincaré diagram  SD1={sd1}  SD2={sd2}{trunc_note}",
                         loc="left", fontsize=9)

            # Multiscale entropy curve -- see analyse_hrv_nonlinear() for why
            # this needs materially more beats than a single SampEn value and
            # is skipped (not fabricated) below a minimum beat count.
            ax_mse = fig.add_subplot(mse_cell)
            style_axes(ax_mse)
            if have_mse:
                ax_mse.plot(mse_scales, mse_values, color=CHART["PURPLE"], lw=1.3,
                           marker="o", ms=3, zorder=2)
                pt_txt = f"  ·  Σ={mse_point:.2f}" if mse_point is not None else ""
                ax_mse.set_title(f"Multiscale entropy{pt_txt}{mse_note}", loc="left",
                                 fontsize=9 if wide else 8)
                ax_mse.set_xlabel("Scale factor", fontsize=8)
                ax_mse.set_ylabel("SampEn", fontsize=8)
                ax_mse.set_xticks(mse_scales)
            else:
                ax_mse.set_title("Multiscale entropy", loc="left", fontsize=8)
                ax_mse.text(0.5, 0.5, f"Needs ≥60 valid RR intervals (have {len(rr_v)})",
                           ha="center", va="center", color=PLOT["muted"],
                           fontsize=8, transform=ax_mse.transAxes)
                ax_mse.set_xticks([]); ax_mse.set_yticks([])

        self.app._slots["poincare"].update(draw_poincare)

    def plot_intervals(self, r: dict) -> None:
        """Violin + box plot for PR / QRS / QT / QTc intervals, and the QTc-RR
        diagnostic on its own on the Morphology & Intervals page."""
        ivl   = r["intervals"]
        self._plot_qtc_rr(ivl)
        self._plot_interval_time(ivl)
        refresh = getattr(self.app, "_refresh_morphology", None)
        if refresh is not None:
            refresh()
        if ivl is None or ivl.empty:
            def draw_unavailable_early(fig):
                ax = fig.add_subplot(111)
                style_axes(ax)
                ax.text(0.5, 0.5, "Interval delineation not computed yet",
                        ha="center", va="center",
                        color=PLOT["muted"], transform=ax.transAxes)
                ax.set_axis_off()
            self.app._slots["intervals"].update(draw_unavailable_early)
            return
        cols  = [c for c in reported_interval_columns(["PR_ms", "QRS_ms", "QT_ms", "QTc_ms"])
                 if c in ivl.columns and ivl[c].notna().sum() > 3]

        # Completion stats echoed into the plot title so an exported figure
        # still carries "measured on 17% of beats" instead of looking like
        # a clean, complete result (same PR/QRS/QT columns run_intervals()
        # grades the sidebar status by).
        _core_cols = [c for c in reported_interval_columns(["PR_ms", "QRS_ms", "QT_ms"])
                      if c in ivl.columns]
        n_ok_ivl    = int((~ivl[_core_cols].isna().any(axis=1)).sum()) if _core_cols else 0
        n_total_ivl = len(ivl)
        pct_ivl     = 100.0 * n_ok_ivl / n_total_ivl if n_total_ivl else 0.0

        if not cols:
            def draw_unavailable(fig):
                ax = fig.add_subplot(111)
                style_axes(ax)
                ax.text(0.5, 0.5,
                        "Interval delineation not available\n"
                        "(requires clear P/Q/S/T waves at high SNR)",
                        ha="center", va="center",
                        color=PLOT["muted"], transform=ax.transAxes, linespacing=1.8)
                ax.set_xticks([])
                ax.set_yticks([])
                for sp in ax.spines.values():
                    sp.set_visible(False)
            self.app._slots["intervals"].update(draw_unavailable)
            return

        legacy_ivl = intervals_use_legacy_definitions(ivl)
        smoothed = ensemble_short_text(ivl)
        palette  = [CHART["BLUE_DARK"], CHART["GREEN_DARK"], CHART["PINK"], CHART["ORANGE_DARK"]]
        col_data = [(col, ivl[col].dropna().values, color)
                    for col, color in zip(cols, palette)]

        # No reference bands (the experimental-context selector they came
        # from was removed) -- every _ref.get(col, ...) below falls
        # through to (None, None), which the drawing code already treats
        # as "no band to draw".
        _ref: "dict[str, tuple[float, float]]" = {}

        # No QTc-RR panel while QT is not reported (models.QT_REPORTED).
        qtrr_fit = qtc_rr_fit(ivl) if QT_REPORTED else None
        have_qtrr = qtrr_fit is not None

        def draw_intervals(fig):
            from matplotlib.gridspec import GridSpec
            n_cols = len(col_data) + (1 if have_qtrr else 0)
            # This figure now arrives from CanvasSlot with constrained_layout
            # active, which would recompute/override the explicit margins
            # below -- opt this one figure out so they stay pixel-identical.
            try:
                fig.set_layout_engine(None)
            except Exception as exc:
                log.debug("draw_intervals: set_layout_engine(None) failed: %s", exc)
            # Definitions line wrapped to the figure width (it was clipped on
            # figures narrower than ~7.6 in); the axes make room for it.
            defs_txt = wrap_fig_text(
                "Legacy interval definitions (older session) — re-run Intervals"
                if legacy_ivl else interval_definitions_text(ivl),
                0.96 * fig.get_figwidth(), 6.5)
            n_def_lines = defs_txt.count("\n") + 1
            gs = GridSpec(1, n_cols, figure=fig,
                          left=0.10, right=0.97, top=0.88,
                          bottom=min(0.30, 0.08 + (n_def_lines - 1) * 0.11
                                     / max(fig.get_figheight(), 1.0)),
                          wspace=0.40)
            title_color = GREEN if pct_ivl >= 90 else ORANGE_DARK if pct_ivl >= 50 else RED
            # A rolling median narrows every distribution below: say so on the figure.
            fig.suptitle(
                f"{n_ok_ivl}/{n_total_ivl} beats measured ({pct_ivl:.0f}%)"
                + (f"  ·  {smoothed}: spread of smoothed values, not beat-to-beat"
                   if smoothed else ""),
                color=title_color, fontsize=9, y=0.985)
            # Which landmarks the numbers come from -- old sessions keep
            # their legacy (Q-nadir / from-R) values until re-run.
            fig.text(0.5, 0.005, defs_txt,
                     ha="center", va="bottom", fontsize=6.5, linespacing=1.1,
                     multialignment="center",
                     color=ORANGE_DARK if legacy_ivl else PLOT["muted"])
            for ci, (col, data, color) in enumerate(col_data):
                ax = fig.add_subplot(gs[0, ci])
                style_axes(ax)
                finite = data[np.isfinite(data)] if len(data) >= 2 else np.array([])
                if len(finite) < 2:
                    ax.text(0.5, 0.5, f"{col.replace('_ms','')}\nn<2",
                            ha="center", va="center", color=PLOT["muted"],
                            transform=ax.transAxes, fontsize=9)
                    ax.set_axis_off()
                    continue
                # Violin
                try:
                    vp = ax.violinplot(finite, positions=[0], widths=0.7,
                                       showmedians=False, showextrema=False)
                    for body in vp["bodies"]:
                        body.set_facecolor(color)
                        body.set_alpha(0.25)
                        body.set_edgecolor(color)
                        body.set_linewidth(0.8)
                except (ValueError, np.linalg.LinAlgError) as exc:
                    log.warning("Violin of %s not drawn (%s): box plot only", col, exc)
                # Box on top of violin
                ax.boxplot(finite, positions=[0], widths=0.18, patch_artist=True,
                           boxprops=dict(facecolor=color, alpha=0.35, linewidth=0.8),
                           medianprops=dict(color="white", lw=2.0),
                           whiskerprops=dict(color=color, lw=1.0, alpha=0.7),
                           capprops=dict(color=color, lw=1.0),
                           flierprops=dict(marker=".", color=MUTED, ms=2, alpha=0.4))
                # Reference range band
                lo_ref, hi_ref = _ref.get(col, (None, None))
                if lo_ref is not None:
                    ax.axhspan(lo_ref, hi_ref, color=color, alpha=0.08, zorder=0)
                    ax.axhline(lo_ref, color=color, lw=0.7, ls=":", alpha=0.5)
                    ax.axhline(hi_ref, color=color, lw=0.7, ls=":", alpha=0.5)
                # Stats annotation (compact)
                med = float(np.median(finite))
                ax.text(0.5, 0.97,
                        f"med {med:.1f}  ±{finite.std():.1f}",
                        ha="center", va="top", color=PLOT["muted"], fontsize=8,
                        transform=ax.transAxes,
                        bbox=dict(boxstyle="round,pad=0.2",
                                  fc=PLOT["axes"], ec="none", alpha=0.8))
                label = col.replace("_ms", "")
                ax.set_title(label, color=color, fontsize=10, pad=4)
                if col == "QT_ms" and len(finite) > 3 and smoothed:
                    ax.set_xlabel("spread not beat-to-beat", color=PLOT["muted"], fontsize=7)
                elif col == "QT_ms" and len(finite) > 3:
                    # Beat-to-beat QT variability on this single lead. It
                    # used to be shown as "dispersion" (max - min QT), but
                    # classical QT dispersion is an inter-LEAD measure of
                    # one beat; the range here is dominated by delineation
                    # outliers, so the robust IQR is shown first.
                    qtv = qt_beat_variability(finite)
                    # Under the axis (no x ticks here): inside it, it met the y ticks.
                    ax.set_xlabel(f"beat-to-beat IQR {qtv['iqr_ms']:.1f}  ·  "
                                  f"range {qtv['range_ms']:.1f} ms",
                                  color=PLOT["muted"], fontsize=7)
                ax.set_ylabel("ms", fontsize=8)
                ax.set_xticks([])
                # Auto-range with padding, extended toward the reference
                # band when it doesn't overlap the data -- ylim used to
                # come from the data percentiles alone, so a band outside
                # that range (e.g. QRS running fast/slow vs. the selected
                # context) was drawn off-screen and never seen. The
                # extension is capped at 2x the data's own spread so a
                # reference band far wider than the data (the opposite
                # failure this tab also showed -- QTc's band filling the
                # whole panel) doesn't swallow the distribution either;
                # past the cap, a small arrow annotation says where the
                # band actually sits instead of silently clipping it.
                p2, p98 = np.percentile(finite, [2, 98])
                spread = p98 - p2
                pad = max(spread * 0.25, 5)
                ylo, yhi = p2 - pad, p98 + pad
                if lo_ref is not None:
                    cap = max(spread * 2.0, pad)
                    if lo_ref < ylo:
                        ylo = max(lo_ref - pad, ylo - cap)
                    if hi_ref > yhi:
                        yhi = min(hi_ref + pad, yhi + cap)
                ax.set_ylim(ylo, yhi)
                if lo_ref is not None and lo_ref < ylo:
                    ax.text(0.5, 0.01, f"ref {lo_ref:.0f}–{hi_ref:.0f} ↓", ha="center",
                            va="bottom", color=color, fontsize=6.5, transform=ax.transAxes)
                elif lo_ref is not None and hi_ref > yhi:
                    ax.text(0.5, 0.99, f"ref {lo_ref:.0f}–{hi_ref:.0f} ↑", ha="center",
                            va="top", color=color, fontsize=6.5, transform=ax.transAxes)

            if have_qtrr:
                draw_qtc_rr(fig.add_subplot(gs[0, n_cols - 1]), qtrr_fit)

        self.app._slots["intervals"].update(draw_intervals)

    def _plot_interval_time(self, ivl: "Optional[pd.DataFrame]") -> None:
        """PR and QRS of every row against its R peak time (the page's
        check that the landmarks hold through the recording)."""
        slot = self.app._slots.get("ivl_time")
        if slot is None:
            return
        series = interval_time_series(ivl)
        if not series:
            slot._draw_fn = None
            slot._show_placeholder()
            return

        def draw(fig):
            axes = fig.subplots(len(series), 1, sharex=True, squeeze=False)[:, 0]
            for ax, (name, (t, v, color)) in zip(axes, series.items()):
                style_axes(ax)
                ax.plot(t, v, ".", ms=2, color=CHART[color], alpha=0.7)
                ax.set_ylabel(f"{name} (ms)", fontsize=8)
                ax.tick_params(labelsize=7)
                fin = v[np.isfinite(v)]
                if len(fin) > 3:
                    lo, hi = np.percentile(fin, [1, 99])
                    pad = max(0.5, 0.3 * (hi - lo))
                    ax.set_ylim(lo - pad, hi + pad)
            axes[-1].set_xlabel("Time (s)", fontsize=8)

        slot.update(draw)

    def _plot_qtc_rr(self, ivl: "Optional[pd.DataFrame]") -> None:
        """The QTc-RR diagnostic of the page, with its numbers in words below."""
        slot = self.app._slots.get("qtc_rr")
        if slot is None:
            return
        fit = qtc_rr_fit(ivl) if ivl is not None and not ivl.empty else None
        lbl = getattr(self.app, "lbl_qtc_rr", None)
        if fit is None:
            slot._draw_fn = None
            slot._show_placeholder()
            if lbl is not None:
                lbl.configure(text="")
            return
        slot.update(lambda fig: draw_qtc_rr(fig.add_subplot(111), fit, annotate=False))
        if lbl is not None:
            # Neighbouring rows of a rolling median share most of their beats.
            what = ("rolling rows, not independent beats" if fit.get("smoothed")
                    else "beats")
            lbl.configure(text=f"slope {fit['slope']:+.3f} ms/ms  ·  r = {fit['r']:.2f}  ·  "
                               f"{len(fit['rr'])} {what} — report QT alongside QTc")

    def plot_beat_template(self, r: dict) -> None:
        """Average beat template, ±1 SD band, and amplitude / morphology distributions.

        All heavy numpy work (beat matrix, SD, per-beat correlations) was pre-computed
        in analyse_core() on the background thread.  This function only renders.
        """
        beat_time   = r.get("beat_time")
        mean_beat   = r.get("beat_template")
        beat_matrix = r.get("beat_matrix")
        beat_sd     = r.get("beat_sd")
        beat_corr   = r.get("beat_corr")
        peak_amps   = r.get("peak_amps")

        if beat_time is None or mean_beat is None or beat_matrix is None:
            return

        n_beats = len(beat_matrix)
        if n_beats < 4:
            log.warning("_plot_beat_template: only %d valid beats — skipping", n_beats)
            return

        stride = max(1, n_beats // 60)  # show at most ~60 individual ghost traces
        # beat_matrix keeps only those ghost traces; beat_corr has every beat.
        n_extracted = len(beat_corr) if beat_corr is not None else n_beats

        wt, src_note = beat_template_overlay(self.app.analysis.wave_template,
                                             r.get("intervals"))
        if wt is None:
            # Step 2 comes before the first measure: show the windows it would
            # start from (the recording gets its template at that run, or when one
            # is dragged here).
            wt, _notice = WaveTemplate.load_default_checked(quiet=True)
            src_note = f"  ·  template: {wt.provenance()}"
        # Windows moved since the displayed intervals: the new ones in colour, the
        # ones those intervals used (wt) stay as grey lines.
        current = self.app.analysis.wave_template
        current = current.landmarks if current is not None else {}
        moved = {k for k, v in current.items()
                 if tuple(v) != tuple(wt.landmarks.get(k, v))}
        if moved:
            src_note = "  ·  colour: current template, grey: as measured (re-run Intervals)"
        drawn = {k: current.get(k, v) if k in moved else v for k, v in wt.landmarks.items()}

        def draw_template(fig):
            ax = fig.add_subplot(111)
            style_axes(ax)
            # Ghost traces (subsampled for performance)
            for beat in beat_matrix[::stride]:
                ax.plot(beat_time, beat, color=PLOT["grid"], lw=0.3, alpha=0.3)
            if beat_sd is not None:
                ax.fill_between(beat_time, mean_beat - beat_sd, mean_beat + beat_sd,
                                color=CHART["BLUE"], alpha=0.2, label="±1 SD")
            ax.plot(beat_time, mean_beat, color=CHART["BLUE"], lw=2.0, label="Mean beat")
            ax.axvline(0, color=RED, lw=1.2, ls="--", alpha=0.8, label="R peak")

            # ── Overlay the wave template windows (beat_template_overlay) ──
            names = [WaveTemplateMiniEditor.WAVE_SHORT_LABELS.get(k, k.replace("_", " "))
                     for k in drawn]
            px_w = max(fig.get_figwidth() * fig.dpi * 0.85, 1.0)
            px_h = max(fig.get_figheight() * fig.dpi * 0.75, 1.0)
            fontsize = 8
            char_px = 0.68 * fontsize * fig.dpi / 72
            span_ms = float(beat_time[-1] - beat_time[0])
            levels = landmark_label_levels([v[0] for v in drawn.values()], names,
                                           span_ms / px_w, char_px)
            row_h = 1.35 * fontsize * fig.dpi / 72 / px_h
            for (wkey, (center_ms, half_ms)), name, level in zip(drawn.items(), names, levels):
                col = WaveTemplateMiniEditor.WAVE_COLORS.get(wkey, GRAY)
                ax.axvline(center_ms, color=col, lw=1.4, ls=":", alpha=0.85, zorder=6)
                ax.axvspan(center_ms - half_ms, center_ms + half_ms,
                           alpha=0.08, color=col, zorder=0)
                if wkey in moved:
                    ax.axvline(wt.landmarks[wkey][0], color=GRAY, lw=1.0, ls=":",
                               alpha=0.8, zorder=5)
                # At the bottom of the axis, on as many rows as they need.
                ax.text(center_ms, 0.02 + level * row_h, name,
                        transform=ax.get_xaxis_transform(), ha="center", va="bottom",
                        color=col, fontsize=fontsize, fontweight="bold", zorder=7,
                        bbox=dict(boxstyle="square,pad=0.05", fc=PLOT["bg"], ec="none", alpha=0.75))

            # ── Where the beats were measured (median of the rows) ──
            measured = measured_landmarks(r.get("intervals"))
            for i, (label, t_ms) in enumerate(measured.items()):
                ax.axvline(t_ms, color=PLOT["text"], lw=1.6, ls="-", alpha=0.9, zorder=8,
                           label="Measured (median of rows)" if i == 0 else None)
                ax.text(t_ms, 0.98, label, transform=ax.get_xaxis_transform(), ha="center",
                        va="top", color=PLOT["text"], fontsize=fontsize, fontweight="bold",
                        zorder=9, bbox=dict(boxstyle="square,pad=0.1", fc=PLOT["bg"],
                                            ec="none", alpha=0.85))

            ax.set_xlabel("Time relative to R peak (ms)")
            ax.set_ylabel("Amplitude (norm.)")
            # One short title line; the template's provenance under it, small,
            # and the legend above the axes on the right: neither wraps over
            # nor hides the beat.
            ax.set_title(f"Mean template  ·  {n_extracted} beats  "
                         f"({len(beat_matrix[::stride])} traces shown)", loc="left", pad=18)
            note = src_note.strip().lstrip("·").strip()
            if note:
                ax.text(0.0, 1.012, wrap_fig_text(note, 0.5 * fig.get_figwidth(), 7.5),
                        transform=ax.transAxes, ha="left", va="bottom", fontsize=7.5,
                        color=PLOT["muted"])
            ax.legend(framealpha=0, loc="lower right", bbox_to_anchor=(1.0, 1.0), ncol=3,
                      fontsize=8, borderaxespad=0.2, handlelength=1.6)

        self.app._slots["beat"].update(draw_template)

        if beat_corr is None or peak_amps is None:
            return
        mean_corr = float(np.nanmean(beat_corr))

        n_bad = int(np.sum(beat_corr < 0.90)) if beat_corr is not None else 0

        def draw_distributions(fig):
            ax_amp, ax_corr = fig.subplots(1, 2)
            for ax in (ax_amp, ax_corr):
                style_axes(ax)
            ax_amp.hist(peak_amps, bins=min(50, max(10, n_beats // 4)),
                        color=CHART["BLUE"], alpha=0.75, edgecolor="none")
            ax_amp.set_xlabel("R-peak amplitude (norm.)")
            ax_amp.set_ylabel("Count")
            ax_amp.set_title("R-peak amplitude", loc="left")

            bins_corr = min(40, max(10, n_beats // 4))
            ax_corr.hist(beat_corr, bins=bins_corr,
                         color=CHART["GREEN"], alpha=0.75, edgecolor="none")
            ax_corr.axvline(mean_corr, color=RED, lw=1.5, ls="--",
                            label=f"mean={mean_corr:.3f}")
            ax_corr.axvline(0.90, color=ORANGE, lw=1.0, ls=":",
                            label="0.90 threshold")
            ax_corr.set_xlabel("Correlation with template")
            ax_corr.set_ylabel("Count")
            title = f"Beat Morphology  ({n_bad} beats < 0.90)"
            ax_corr.set_title(title, loc="left",
                              color=(ORANGE if n_bad > n_beats * 0.1 else PLOT["text"]))
            ax_corr.legend(framealpha=0)

        self.app._slots["beat_dist"].update(draw_distributions)

    def plot_quality_panel(self, r: dict, t: MetricTable) -> None:
        """The Signal & Detection tab's quality panel: the values from the
        metric table, the correlation over time and its histogram.

        Surfaces numbers the app already computes: mean beat-to-template
        correlation, % of beats below the 0.90 threshold, the artifact-
        correction breakdown. This is a judgment about DATA TRUSTWORTHINESS,
        not physiology -- deliberately has no experimental-context-dependent
        reference ranges. The score itself follows detection, not results
        (TabDetectionMixin._refresh_quality_live).
        """
        # sq_noisy_time: duration-weighted counterpart of sq_badbeats -- see
        # update_kpis() for why a beat-count percentage can understate noise
        # burden on rodent ECG.
        for key, text in quality_tile_texts(t).items():
            lbl = self.app._quality_vals.get(key)
            if lbl is None:
                continue
            sub = getattr(lbl, "sub_label", None)
            if sub is not None and "  (" in text:
                # "0.1%  (1/1636)": the value, and its beats under it
                text, _sep, count = text.partition("  (")
                sub.configure(text=count.rstrip(")"))
            elif sub is not None:
                sub.configure(text="")
            lbl.configure(text=text)

        beat_corr = r.get("beat_corr")
        if beat_corr is None or len(beat_corr) <= 4 or self.app.detection.rpeaks_ok is None:
            return
        # Times of the beats actually scored (edge beats are not), from
        # the results; the windowed peaks only for older results.
        _rp = None
        if r.get("beat_corr_t_s") is None:
            _wp = self.app._windowed_peaks()
            _rp = (_wp if _wp is not None else self.app.detection.rpeaks_ok
                   ).astype(float) / self.app.signal.fs
        _bc_t, _bc_v = beat_quality_times(r, _rp)
        n_pts = len(_bc_v)

        # Rolling 50-beat mean over the aligned (time, corr) pairs, so
        # the line has exactly one time per value.
        _win = min(50, max(10, n_pts // 20)) if n_pts >= 10 else 0
        if _win >= 2 and n_pts >= _win:
            _kern = np.ones(_win) / _win
            _roll = np.convolve(_bc_v, _kern, mode="valid")
            _roll_t = _bc_t[_win - 1: _win - 1 + len(_roll)]
        else:
            _roll = np.array([])
            _roll_t = np.array([])

        def _compact(ax) -> None:
            style_axes(ax)
            ax.tick_params(labelsize=7)

        def draw_quality_time(fig):
            ax = fig.add_subplot(111)
            _compact(ax)
            if len(_bc_v) == 0:
                # No (time, corr) pair -- only possible for older
                # results without beat times when the windowed peaks
                # are empty (e.g. mid session restore). Nothing valid
                # to plot this frame.
                ax.text(0.5, 0.5, "No quality data for the current window",
                        transform=ax.transAxes, ha="center", va="center",
                        fontsize=8, color=PLOT["muted"])
                return
            # Scatter individual beats, coloured by quality
            if len(_bc_t) != len(_bc_v):
                log.debug("quality plot length mismatch: %d vs %d",
                          len(_bc_t), len(_bc_v))
            sc = ax.scatter(_bc_t, _bc_v, s=2, c=_bc_v, cmap="viridis",
                            vmin=0.7, vmax=1.0, alpha=0.35, rasterized=True, zorder=2)
            if len(_roll_t) and len(_roll):
                ax.plot(_roll_t, _roll, color=CHART["BLUE"], lw=1.4, zorder=3,
                        label=f"rolling mean (n={_win})")
            ax.axhline(0.90, color=ORANGE, lw=1.0, ls=":", alpha=0.8,
                       label="threshold 0.90")
            ax.set_xlabel("Time (s)", fontsize=7)
            ax.set_ylim(max(0, float(np.nanmin(_bc_v)) - 0.05), 1.02)
            ax.legend(framealpha=0, fontsize=6, loc="lower right")
            try:
                # The only key to the point colours.
                cb = fig.colorbar(sc, ax=ax, fraction=0.05, pad=0.02, aspect=12,
                                  ticks=[0.7, 0.85, 1.0])
                cb.set_label("correlation", fontsize=6, color=PLOT["muted"])
                cb.ax.tick_params(labelsize=6, length=2, colors=PLOT["muted"])
                cb.outline.set_edgecolor(PLOT["border"])
            except Exception as e:
                log.debug("colorbar render failed: %s", e)

        dst = self.app._slots.get("quality_time")
        if dst is not None:
            dst.update(draw_quality_time)

        _bc_all = np.asarray(beat_corr, dtype=float)
        _bc_all = _bc_all[np.isfinite(_bc_all)]

        def draw_quality_hist(fig):
            ax = fig.add_subplot(111)
            _compact(ax)
            if not len(_bc_all):
                return
            # Same bin rule as the Beat Template's correlation histogram.
            ax.hist(_bc_all, bins=min(40, max(10, len(_bc_all) // 4)),
                    color=CHART["GREEN"], alpha=0.75, edgecolor="none")
            ax.axvline(0.90, color=ORANGE, lw=1.0, ls=":")
            ax.set_xlabel("Correlation with template", fontsize=7)

        dst = self.app._slots.get("quality_hist")
        if dst is not None:
            dst.update(draw_quality_hist)

    def plot_table_views(self, r: dict) -> None:
        """What reads the shared table of *r*: the Signal & Detection tab's quality
        panel, the Rhythm & HRV page and its RR-asymmetry plot. The Report tab
        follows on its own (ExportController.report_signature).
        """
        rr_ms = r.get("rr_ms", np.array([]))

        # RR-asymmetry indices (shown in the table, the plot and the report).
        # Literature conventions (rr_asymmetry_indices, RR_ASYMMETRY_TEXT):
        # Porta PI = accelerations / off-line points, Guzik GI = deceleration
        # share of the distances to the identity line; symmetry → 50 %.
        # Successive VALID differences only: a ΔRR across an excluded
        # interval (e.g. into/out of a pause) is dropped, not counted.
        rr_a_v, rr_b_v = successive_valid_pairs(
            np.asarray(rr_ms, dtype=float), self._rr_valid(r))
        have_asym = len(rr_a_v) >= 8
        asym_ix: "Optional[dict]" = (rr_asymmetry_indices(rr_a_v, rr_b_v)
                                     if have_asym else None)

        t = build_metric_table(
            r, sig_quality=self.app.detection.sig_quality,
            artifact_report=self.app.analysis.artifact_report,
            window=self._report_window(), signal_end_s=self._signal_end_s(),
            asymmetry=asym_ix, quality_coverage=self.app.detection.quality_coverage())

        self.plot_quality_panel(r, t)
        self.plot_rhythm_view(t)

        # ── asymmetry: RR asymmetry (Porta / Guzik index), Rhythm & HRV ───────
        if asym_ix is None:
            def draw_no_asymmetry(fig):
                ax = fig.add_subplot(111)
                style_axes(ax)
                ax.text(0.5, 0.5, f"Needs ≥ {MIN_PAIRS_ASYMMETRY} successive valid RR pairs",
                        ha="center", va="center", color=PLOT["muted"],
                        transform=ax.transAxes)
                ax.set_axis_off()

            dst = self.app._slots.get("asymmetry")
            if dst is not None:
                dst.update(draw_no_asymmetry)
        else:
            diff = rr_b_v - rr_a_v
            n_dec = asym_ix["n_dec"]    # decelerations (RR lengthens)
            n_acc = asym_ix["n_acc"]    # accelerations (RR shortens)
            n_tot = asym_ix["n_tot"]
            porta_pct = asym_ix["porta_pct"]
            guzik_pct = asym_ix["guzik_pct"]
            # ΔRR histogram (signed)
            drr_clip = np.clip(diff, -60, 60)

            _porta_pct  = porta_pct
            _guzik_pct  = guzik_pct
            _n_dec = n_dec; _n_acc = n_acc; _n_tot = n_tot
            _n_off = asym_ix["n_off"]; _n_zero = asym_ix["n_zero"]
            _drr_clip = drr_clip

            def draw_asymmetry(fig):
                ax_bar, ax_hist = fig.subplots(1, 2)
                style_axes(ax_bar); style_axes(ax_hist)

                # Bar chart: shares of the OFF-line pairs (ΔRR ≠ 0), the
                # Porta PI denominator -- the acceleration bar IS the PI and
                # the 50 % line is symmetry. ΔRR = 0 pairs are counted aside.
                cats  = ["Decelerations\n(RR↑)", "Accelerations\n(RR↓)"]
                vals2 = ([_n_dec / _n_off * 100, _n_acc / _n_off * 100]
                         if _n_off else [0.0, 0.0])
                colors2 = [RED, CHART["BLUE_DARK"]]
                bars = ax_bar.bar(cats, vals2, color=colors2, alpha=0.80, width=0.5)
                ax_bar.axhline(50, color=BORDER2, lw=1.2, ls="--", alpha=0.7)
                ax_bar.set_ylabel("% of pairs with ΔRR ≠ 0")
                ax_bar.set_ylim(0, 105)
                for bar, v in zip(bars, vals2):
                    ax_bar.text(bar.get_x() + bar.get_width() / 2,
                                v + 1.5, f"{v:.1f}%" if _n_off else "—",
                                ha="center", va="bottom", fontsize=8, color=PLOT["text"])
                ax_bar.set_xlabel(f"No change (ΔRR = 0): {_n_zero} of {_n_tot} pairs",
                                  fontsize=8)

                def _pct(v):
                    return f"{v:.1f}%" if np.isfinite(v) else "—"
                porta_str = f"Porta PI={_pct(_porta_pct)}  Guzik GI={_pct(_guzik_pct)}"
                ax_bar.set_title(f"RR Asymmetry  ({porta_str})", loc="left", fontsize=8)
                ax_bar.tick_params(axis="x", labelsize=8)

                # ΔRR histogram
                ax_hist.hist(_drr_clip[_drr_clip < 0], bins=30,
                             color=CHART["BLUE_DARK"], alpha=0.70, label="accelerations")
                ax_hist.hist(_drr_clip[_drr_clip > 0], bins=30,
                             color=RED, alpha=0.70, label="decelerations")
                ax_hist.axvline(0, color=BORDER2, lw=1.2, ls="--")
                ax_hist.set_xlabel("ΔRR (ms)")
                ax_hist.set_ylabel("Beats")
                ax_hist.set_title("ΔRR Distribution", loc="left", fontsize=8)
                ax_hist.legend(framealpha=0, fontsize=8)

            dst = self.app._slots.get("asymmetry")
            if dst is not None:
                dst.update(draw_asymmetry)

    # ── Rhythm & HRV page ─────────────────────────────────────────────────

    def plot_rhythm_view(self, t: MetricTable) -> None:
        """KPI cards, metric table and basis lines of the Rhythm & HRV page,
        from the shared table only (no-op until that page is built)."""
        self._rhythm_table = t
        cards = getattr(self.app, "_rhythm_cards", None)
        if not cards:
            return
        for card in rhythm_cards(t):
            widgets = cards[card.key]
            widgets["value"].configure(text=card.value)
            widgets["unit"].configure(text=card.unit)
            widgets["note"].configure(text=card.note)
        labels = self.app._rhythm_labels
        n_excl = t.value("rr.n_excluded", None)
        labels["excluded"].configure(
            text=(f"{MISSING} excluded" if n_excl is None
                  else f"{n_excl} excluded (hollow red markers)"),
            text_color=ORANGE if n_excl else PLOT["muted"])
        labels["nonlinear_basis"].configure(text=nonlinear_basis_text(t))
        labels["asymmetry"].configure(
            text=asymmetry_text(t) if t.has("hr.n_valid") else MISSING)
        self.refresh_rhythm_table()

    def refresh_rhythm_table(self) -> None:
        """Fill the metric table from the last shared table, honouring Show all."""
        box = getattr(self.app, "txt_rhythm_metrics", None)
        t = getattr(self, "_rhythm_table", None)
        if box is None or t is None:
            return
        rows = rhythm_rows(t, show_all=self.app.ui.hrv_show_all)
        box.configure(state="normal")
        box.delete("1.0", "end")
        box.insert("end", "Metric\tValue\tUnit\tComputed on\n", "head")
        group = None
        for row in rows:
            if row.group != group:
                group = row.group
                box.insert("end", f"{group}\n", "group")
            box.insert("end", f"{row.label}\t{row.value}\t{row.unit}\t{row.basis}\n",
                       "extra" if row.tier == TIER_ALL else "row")
        box.delete("end-1c", "end")
        box.configure(state="disabled")
        self.fit_rhythm_table()

    def fit_rhythm_table(self) -> None:
        """The table grows with its rows: the page scrolls, not the table."""
        box = getattr(self.app, "txt_rhythm_metrics", None)
        if box is None:
            return
        try:
            n = box.count("1.0", "end", "displaylines")
        except Exception as exc:
            log.debug("fit_rhythm_table: %s", exc)
            return
        n = n[0] if isinstance(n, tuple) else n
        n = max(int(n or 0), int(box.index("end-1c").split(".")[0]))
        # Tk counts its height in lines without their spacing: from the pixels
        # of the laid-out text when known.
        try:
            px = box.count("1.0", "end", "ypixels")
            px = px[0] if isinstance(px, tuple) else px
            n = max(n, math.ceil(int(px or 0) / tkfont.Font(font=box.cget("font")).metrics("linespace")))
        except Exception as exc:
            log.debug("fit_rhythm_table pixels: %s", exc)
        n += 1
        if int(box.cget("height")) != n:
            box.configure(height=n)

    def reset_rhythm_view(self) -> None:
        self.plot_rhythm_view(MetricTable())

    def reset_result_plots(self) -> None:
        """Clear stored draw_fn on every result-plot slot.

        Prevents stale draw functions from a previous file replaying
        on window resize after a new file is loaded. A frame that outlives the
        change (Sliding keeps its frame through a peak edit, under the banner)
        keeps its figure: the same state shows the same screen. The events
        stay with their selection, so the zoom follows once the change is done.
        """
        a = self.app.analysis
        run = getattr(a, "arrhythmia_run", None)
        selected = run is not None and self._event_selected()
        kept = {"epochs": a.epoch_df, "rolling_hrv": a.rolling_hrv_df,
                "arr_ribbon": run, "arr_detail": run if selected else None}
        result_slots = (
            "rr", "rr_hist",
            "poincare", "psd",
            "intervals", "qtc_rr", "ivl_time",
            "beat", "beat_dist",
            "epochs", "rolling_hrv", "autonomic", "event_locked",
            "arr_detail", "arr_ribbon",
            # Rhythm & HRV tab: non-linear details
            "asymmetry",
            # Signal & Detection tab: quality panel
            "quality_time", "quality_hist",
        )
        for name in result_slots:
            slot = self.app._slots.get(name)
            if slot is not None and kept.get(name) is None:
                slot._draw_fn = None
                slot._show_placeholder()
        lbl_qtc = getattr(self.app, "lbl_qtc_rr", None)
        if lbl_qtc is not None:
            lbl_qtc.configure(text="")
        if selected:
            self.app.after(0, self._redraw_selected_event)

    def _event_selected(self) -> bool:
        a = self.app.analysis
        return 0 <= a.arr_selected_idx < len(a.arrhythmia_events)

    def _redraw_selected_event(self) -> None:
        """The zoom on the selected event, with the peaks now current."""
        if self._event_selected():
            self.app._draw_arr_detail()

    def reset_tab_status_labels(self) -> None:
        """Reset per-tab status labels and disable action buttons.

        Called on new file load so labels from the previous analysis
        (e.g. "Done LFn=25.0%") don't persist after loading a new file.
        """
        _neutral = "  Click Analyze all first"
        if self.app.lbl_freq_status is not None:
            self.app.lbl_freq_status.configure(text=_neutral, text_color=PLOT["muted"])  # type: ignore[union-attr]
        if self.app.lbl_nonlin_status is not None:
            self.app.lbl_nonlin_status.configure(text=_neutral, text_color=PLOT["muted"])  # type: ignore[union-attr]
        lbl_ivl = getattr(self.app, "lbl_ivl_status", None)
        if lbl_ivl is not None:
            lbl_ivl.configure(text=_neutral, text_color=PLOT["muted"])
        lbl_arr = getattr(self.app, "lbl_arrhythmia_status", None)
        # Still true of the events kept on screen (as for Sliding below).
        if lbl_arr is not None and getattr(self.app.analysis, "arrhythmia_run", None) is None:
            lbl_arr.configure(text="  Click Analyze all first", text_color=PLOT["muted"])
        lbl_roll = getattr(self.app, "lbl_roll_status", None)
        if lbl_roll is not None and self.app.analysis.rolling_hrv_df is None:
            lbl_roll.configure(text="  Click Analyze all first", text_color=PLOT["muted"])
        lbl_auto = getattr(self.app, "lbl_auto_status", None)
        if lbl_auto is not None:
            lbl_auto.configure(text=self.app.analysis_ctrl.AUTONOMIC_IDLE_TEXT,
                               text_color=PLOT["muted"])
        self.app._set_result_btns_enabled(
            False, ("btn_run_freq", "btn_run_nonlin", "btn_run_dfa", "btn_run_ivl", "btn_run_arrhythmia"))

    def reset_hrv_readouts(self) -> None:
        """Results dropped on the same file (peak edit, artifact review): the
        status labels and raw text boxes follow the cards, with the same text
        as after a UI rebuild, and the Recompute buttons wait for Analyze. No
        job's result will land any more, so the tabs stop reading computing."""
        for attr in ("lbl_freq_status", "lbl_nonlin_status", "lbl_ivl_status"):
            lbl = getattr(self.app, attr, None)
            if lbl is not None:
                lbl.configure(text="  Click Analyze all first", text_color=PLOT["muted"])
        for attr in ("txt_rr", "txt_td", "txt_fd", "txt_nl"):
            box = getattr(self.app, attr, None)
            if box is not None:
                self.app._set_textbox(box, "")   # its TSV for Copy goes with it
        if self.app.analysis.epoch_df is None:
            self.app.analysis_ctrl.clear_epochs_view()
        self.app._set_result_btns_enabled(
            False, ("btn_run_freq", "btn_run_nonlin", "btn_run_dfa", "btn_run_ivl"))
        self.app.ui.running_modules.clear()

    def reset_kpis(self) -> None:
        """Reset all KPI labels to dash when results are invalidated."""
        for key in ("hr_mean", "hr_range", "rr_mean", "n_beats",
                    "sdnn", "rmssd", "pnn6", "dur",
                    "sq_score", "sq_corr", "sq_badbeats", "sq_noisy_time",
                    "sq_artifact"):
            widget = self.app._kpi.get(key)
            if widget is not None:
                widget.configure(text="--")
        # The quality panel's result-based values (the score and the detector
        # agreement follow the peaks: _refresh_quality_live).
        for key, widget in getattr(self.app, "_quality_vals", {}).items():
            if key not in ("sq_score", "sq_agree"):
                widget.configure(text="—")
                sub = getattr(widget, "sub_label", None)
                if sub is not None:
                    sub.configure(text="")
        for key in ("hr_mean", "n_beats", "dur"):
            widget = self.app._topbar_vals.get(key)
            if widget is not None:
                widget.configure(text="—")
        self.reset_rhythm_view()

    def update_kpis(self) -> None:
        if self.app.analysis.results is None:
            return
        t = build_metric_table(
            self.app.analysis.results, sig_quality=self.app.detection.sig_quality,
            artifact_report=self.app.analysis.artifact_report,
            window=self._report_window(), signal_end_s=self._signal_end_s(),
            asymmetry=None, quality_coverage=self.app.detection.quality_coverage())

        # Tiles are optional: only those a view registered in _kpi are
        # written (the right panel's STATISTICS, which held them all, is
        # gone -- Rhythm & HRV, the quality panel and Report read the table).
        kpi = self.app._kpi

        def put(key: str, text: str) -> None:
            widget = kpi.get(key)
            if widget is not None:
                widget.configure(text=text)

        # Value text is bare (no unit suffix) -- units are baked into the
        # tiles once at construction (make_stat_tile's unit=).
        put("hr_mean", t.raw_text("hr.mean", 0))
        put("hr_range", f"{t.raw_text('hr.min', 0)}–{t.raw_text('hr.max', 0)}")
        put("rr_mean", t.raw_text("rr.mean", 0))
        put("n_beats", str(t.value("hr.n_valid", "—")))
        put("sdnn", t.raw_text("hrv_time.HRV_SDNN", 1))
        put("rmssd", t.raw_text("hrv_time.HRV_RMSSD", 1))
        put("pnn6", t.raw_text("hrv_time.HRV_pNN6", 1))
        # Analysed duration (window end − start) -- not rdf's last Time_s,
        # the absolute time of the last beat.
        put("dur", t.raw_text("core.duration_s", 0))

        # Compact mirrors of a few tiles -- same source numbers.
        for key, widget in self.app._topbar_vals.items():
            src = kpi.get(key)
            if src is not None:
                widget.configure(text=src.cget("text"))

        # ── Signal Quality tiles ────────────────────────────────────────────
        # Same texts as plot_quality_panel()'s Signal Quality panel.
        score = self.app.detection.sig_quality
        put("sq_score", f"{score}" if score is not None else "—")
        # sq_noisy_time: duration-weighted counterpart to sq_badbeats: rodent ECG is prone
        # to EMG contamination from near-constant movement/grooming, so a
        # beat-count percentage alone can understate how much of the actual
        # recording TIME is unreliable (a corrupted stretch may have very
        # few beats detected at all). Each RR interval's duration goes to
        # the quality of the scored beat it starts at (noisy_time_pct).
        for key, text in quality_tile_texts(t).items():
            put(key, text)
