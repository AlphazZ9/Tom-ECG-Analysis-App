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
Breathing rows); they are not saved in the session and take no part in the
other analyses. Mixin of ECGApp (see ecg/ui/app.py).
"""
from __future__ import annotations

import csv
import logging
import threading
from typing import TYPE_CHECKING, Any, Optional

import customtkinter as ctk  # type: ignore[import-untyped]
import numpy as np

from ecg.experimental import respiration as resp
from ecg.ui import theme as th
from ecg.ui.freshness import NOT_COMPUTED, OUT_OF_DATE, UP_TO_DATE
from ecg.ui.plots import CanvasSlot
from ecg.ui.tab_keys import TAB_BREATHING
from ecg.ui.theme import (
    BG, CARD_PAD, FONT_HINT, FONT_SMALL, MUTED, ORANGE, PAGE_GAP, PAGE_PAD_X, PAGE_PAD_Y,
    SPACE_S, TEXT, button_style, card_style, input_style,
)
from ecg.ui.widgets import make_stat_tile

# pyright: reportGeneralTypeIssues=false
if TYPE_CHECKING:
    from ecg.ui.app import ECGApp

log = logging.getLogger("ecg")

VIEW_S = 10.0           # seconds of trace shown at a time

# (key of breath_metrics, tile label, unit, format)
_TILES = (
    ("br_n", "Breaths", "", "{:.0f}"),
    ("br_rate", "Rate (median)", "/min", "{:.0f}"),
    ("br_iv_cv", "Interval CV", "%", "{:.1f}"),
    ("br_iv_rmssd", "Interval RMSSD", "ms", "{:.0f}"),
    ("br_burst_ms", "Burst duration", "ms", "{:.0f}"),
    ("br_pauses", "Pauses", "", "{:.0f}"),
    ("br_sighs", "Sighs", "", "{:.0f}"),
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


def draw_breathing(fig: Any, res: "resp.Breaths", x: np.ndarray, fs: float, t0: float,
                   view: float, rpeaks: "Optional[np.ndarray]" = None) -> None:
    """Trace with the bursts and the envelope (*view* .. *view* + VIEW_S s
    from the trace start), the breathing rate over the recording with the
    heart rate, and the histogram of the breath intervals."""
    P = th.PLOT
    gs = fig.add_gridspec(3, 4, height_ratios=(1.1, 0.9, 1.1))
    ax1 = fig.add_subplot(gs[0, :])
    ax2 = fig.add_subplot(gs[1, :], sharex=ax1)
    ax3 = fig.add_subplot(gs[2, :3])
    ax4 = fig.add_subplot(gs[2, 3])
    dur = len(x) / fs
    a = max(0.0, min(view, dur - VIEW_S))
    b = min(dur, a + VIEW_S)
    i0, i1 = int(a * fs), int(b * fs)
    ax1.plot(t0 + np.arange(i0, i1) / fs, x[i0:i1], lw=0.5, color=P["raw"])
    shown = (res.t_off >= a) & (res.t_on <= b)
    for on, off in zip(res.t_on[shown], res.t_off[shown]):
        ax1.axvspan(t0 + on, t0 + off, color=ORANGE, alpha=0.25, lw=0)
    ax1.set_ylabel("ECG")
    m = (res.env_t >= a) & (res.env_t <= b)
    base = float(np.median(res.envelope))
    ax2.plot(t0 + res.env_t[m], res.envelope[m], lw=0.6, color=P["muted"], label="activity")
    ax2.plot(t0 + res.env_t[m], res.smooth[m] + base, lw=1.0, color=P["signal"],
             label="smoothed")
    pm = (res.t_peak >= a) & (res.t_peak <= b)
    ax2.plot(t0 + res.t_peak[pm], np.interp(res.t_peak[pm], res.env_t, res.smooth) + base,
             "o", ms=3, color=ORANGE, label="breath")
    ax2.set_ylabel("Activity")
    ax2.legend(loc="upper right", fontsize=7, frameon=False, labelcolor=P["text"], ncol=3)
    ax1.set_xlim(t0 + a, t0 + b)
    ax2.set_xlabel("Time (s)")

    t_r, rate = resp.rate_series(res)
    if len(rate):
        ax3.plot(t0 + t_r, rate, ".", ms=2.5, color=P["signal"], label="breathing")
        ax3.axhline(res.rate_bpm, ls="--", lw=0.8, color=P["signal"], alpha=0.7)
        pause, _sigh = resp.pauses_and_sighs(res)
        if pause.any():
            ax3.plot(t0 + t_r[pause], rate[pause], "v", ms=4, color=ORANGE, label="pause")
        ax3.axvspan(t0 + a, t0 + b, color=P["grid"], alpha=0.5, lw=0)
    ax3.set_ylabel("Breaths / min")
    ax3.set_xlabel("Time (s)")
    if rpeaks is not None and len(rpeaks) > 2:
        rp = np.asarray(rpeaks, dtype=float)
        hr = 60.0 * fs / np.diff(rp)
        ok = (hr > 0) & np.isfinite(hr)
        tw = ax3.twinx()
        # a 5 s running median: the heart rate's trend beside the breathing
        th_ = t0 + rp[1:][ok] / fs
        hr = hr[ok]
        step = max(1, len(hr) // 3000)
        k = max(1, int(5.0 / max(1e-9, np.median(np.diff(rp)) / fs)))
        from scipy.ndimage import median_filter
        tw.plot(th_[::step], median_filter(hr, size=k, mode="nearest")[::step], lw=0.9,
                color=P["threshold"], alpha=0.8, label="heart rate")
        tw.set_ylabel("HR (bpm)", color=P["threshold"])
        tw.tick_params(colors=P["muted"], labelsize=8)
        for s in tw.spines.values():
            s.set_color(P["border"])
        h1, l1 = ax3.get_legend_handles_labels()
        h2, l2 = tw.get_legend_handles_labels()
        ax3.legend(h1 + h2, l1 + l2, loc="upper right", fontsize=7, frameon=False,
                   labelcolor=P["text"], ncol=3)
    iv = res.intervals * 1000.0
    if len(iv):
        hi = float(np.percentile(iv, 99.5)) * 1.1
        ax4.hist(iv[iv <= hi], bins=40, color=P["signal"], alpha=0.8)
        ax4.axvline(float(np.median(iv)), ls="--", lw=0.8, color=P["muted"])
    ax4.set_xlabel("Breath interval (ms)")
    ax4.set_ylabel("Count")
    for ax in (ax1, ax2, ax3, ax4):
        ax.set_facecolor(P["axes"])
        ax.grid(True, color=P["grid"], lw=0.5)
        ax.tick_params(colors=P["muted"], labelsize=8)
        ax.yaxis.label.set_color(P["text"])
        ax.xaxis.label.set_color(P["text"])
        for s in ax.spines.values():
            s.set_color(P["border"])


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

        top = ctk.CTkFrame(page, **card_style())
        top.grid(row=0, column=0, sticky="ew", padx=PAGE_PAD_X, pady=(PAGE_PAD_Y, PAGE_GAP))
        t = ctk.CTkFrame(top, fg_color="transparent")
        t.pack(fill="x", padx=CARD_PAD - SPACE_S, pady=CARD_PAD - SPACE_S)
        bar = ctk.CTkFrame(t, fg_color="transparent")
        bar.pack(fill="x")
        self._br_ent: "dict[str, ctk.CTkEntry]" = {}
        for key, label, val in (("lo", "Band (Hz)", resp.EMG_BAND_HZ[0]),
                                ("hi", "–", resp.EMG_BAND_HZ[1]),
                                ("pre", "Blank QRS (ms) −", resp.QRS_BLANK_MS[0]),
                                ("post", "+", resp.QRS_BLANK_MS[1]),
                                ("k", "Sensitivity k", 0.5)):
            ctk.CTkLabel(bar, text=label, font=FONT_SMALL, text_color=MUTED
                         ).pack(side="left", padx=(0, 4))
            e = ctk.CTkEntry(bar, width=60, **input_style())
            e.insert(0, f"{val:g}")
            e.pack(side="left", padx=(0, 10))
            e.bind("<Return>", lambda _e: self._run_breathing())
            self._br_ent[key] = e
        self.btn_br_tune = ctk.CTkButton(bar, text="Auto-tune", width=0,
                                         command=lambda: self._run_breathing(tune=True),
                                         **button_style("primary"))
        self.btn_br_tune.pack(side="left", padx=(4, 6))
        self.btn_br_run = ctk.CTkButton(bar, text="Find breaths", width=0,
                                        command=self._run_breathing, **button_style("secondary"))
        self.btn_br_run.pack(side="left", padx=(0, 6))
        self.btn_br_csv = ctk.CTkButton(bar, text="Export CSV…", width=0, state="disabled",
                                        command=self._export_breathing_csv,
                                        **button_style("secondary"))
        self.btn_br_csv.pack(side="left")
        ctk.CTkLabel(t, text="Breaths found as the bursts of fast activity between the beats "
                     "(respiratory muscles). Still being developed: check the shaded bursts. "
                     "Auto-tune picks, for this recording, the blanking around the beats, the "
                     "band with the clearest breathing rhythm and the k giving one regular "
                     "burst per cycle; Find breaths uses the settings as typed (lower k finds "
                     "weaker bursts). Not saved in the session.",
                     font=FONT_HINT, text_color=MUTED, anchor="w", justify="left",
                     wraplength=1100).pack(fill="x", pady=(6, 0))
        self.lbl_br_tune = ctk.CTkLabel(t, text="", font=FONT_HINT, text_color=MUTED,
                                        anchor="w", justify="left")
        self.lbl_br_tune.pack(fill="x")
        self.lbl_br_status = ctk.CTkLabel(t, text="", font=FONT_SMALL, text_color=TEXT,
                                          anchor="w", justify="left")
        self.lbl_br_status.pack(fill="x")

        tiles = ctk.CTkFrame(page, fg_color="transparent")
        tiles.grid(row=1, column=0, sticky="ew", padx=PAGE_PAD_X, pady=(0, PAGE_GAP))
        self._br_tiles: "dict[str, Any]" = {}
        for i, (key, label, unit, _f) in enumerate(_TILES):
            tiles.grid_columnconfigure(i, weight=1, uniform="brt")
            tile = make_stat_tile(tiles, label, "—", unit=unit, card=True)
            tile.grid(row=0, column=i, sticky="ew", padx=(0 if i == 0 else 6, 0))
            self._br_tiles[key] = tile

        plot = ctk.CTkFrame(page, **card_style())
        plot.grid(row=2, column=0, sticky="nsew", padx=PAGE_PAD_X, pady=(0, PAGE_PAD_Y))
        nav = ctk.CTkFrame(plot, fg_color="transparent")
        nav.pack(fill="x", padx=SPACE_S, pady=(SPACE_S, 0))
        for text, d in (("◀◀", -6.0), ("◀", -1.0), ("▶", 1.0), ("▶▶", 6.0)):
            ctk.CTkButton(nav, text=text, width=36, command=lambda d=d: self._breathing_step(d),
                          **button_style("secondary")).pack(side="left", padx=(0, 4))
        self.lbl_br_view = ctk.CTkLabel(nav, text="", font=FONT_HINT, text_color=MUTED)
        self.lbl_br_view.pack(side="left", padx=(6, 0))
        holder = ctk.CTkFrame(plot, fg_color="transparent")
        holder.pack(fill="both", expand=True, padx=SPACE_S, pady=SPACE_S)
        self._slots["breathing"] = CanvasSlot(holder, 12, 7.0, toolbar=True,
                                              placeholder="Open the tab after Detect Peaks")
        self._refresh_breathing_tab()

    # ── state ─────────────────────────────────────────────────────

    def _breathing_current(self: ECGApp) -> "Optional[resp.Breaths]":
        return getattr(self.analysis, "breathing", None)

    def _breathing_state(self: ECGApp) -> str:
        res = self._breathing_current()
        if res is None:
            return NOT_COMPUTED
        rp = self.detection.rpeaks_ok
        n = 0 if rp is None else len(rp)
        return UP_TO_DATE if self.analysis.breathing_basis == n else OUT_OF_DATE

    def _breathing_on_open(self: ECGApp) -> None:
        """Opening the tab finds the breaths (auto-tuned) when there are beats
        and no breaths yet."""
        rp = self.detection.rpeaks_ok
        if (self._breathing_current() is None and rp is not None and len(rp)
                and not getattr(self, "_br_busy", False)):
            self._run_breathing(tune=True)
        else:
            self._refresh_breathing_tab()

    def _refresh_breathing_tab(self: ECGApp) -> None:
        if not hasattr(self, "lbl_br_status"):
            return
        state = self._breathing_state()
        try:
            self.tabs.set_state(TAB_BREATHING, state,
                                ("found on earlier peaks: Find breaths again",)
                                if state == OUT_OF_DATE else ())
        except Exception as exc:
            log.debug("breathing tab state: %s", exc)
        res = self._breathing_current()
        met = resp.breath_metrics(res)
        for key, _l, _u, fmt in _TILES:
            v = met.get(key, float("nan"))
            self._br_tiles[key].value_label.configure(
                text=fmt.format(v) if np.isfinite(v) else "—")
        tu = getattr(self.analysis, "breathing_tuning", None)
        self.lbl_br_tune.configure(text=("Auto-tuned for this recording: " + tu.text())
                                   if tu is not None else "")
        self.btn_br_csv.configure(state="normal" if res is not None and res.n else "disabled")
        if res is None:
            if not getattr(self, "_br_busy", False):
                self.lbl_br_status.configure(text="", text_color=TEXT)
            self._slots["breathing"].update(lambda fig: None)
            self.lbl_br_view.configure(text="")
            return
        stale = state == OUT_OF_DATE
        self.lbl_br_status.configure(
            text=(f"{res.n} breaths  ·  rate {res.rate_bpm:.0f} /min (median)  ·  "
                  f"rhythm {res.dominant_hz:.2f} Hz"
                  + ("  ·  ⚠ found on earlier peaks: Find breaths again" if stale else "")
                  if res.n else "; ".join(res.notes) or "No breath found."),
            text_color=ORANGE if stale or not res.n else TEXT)
        self._draw_breathing()

    def _draw_breathing(self: ECGApp) -> None:
        res = self._breathing_current()
        x = self.signal.raw
        if res is None or x is None:
            return
        fs = float(self.signal.fs)
        t = self.signal.time
        t0 = float(t[0]) if t is not None and len(t) else 0.0
        dur = len(x) / fs
        self._br_view = float(np.clip(self._br_view, 0.0, max(0.0, dur - VIEW_S)))
        view = self._br_view
        self.lbl_br_view.configure(
            text=f"trace {t0 + view:.1f}–{t0 + min(dur, view + VIEW_S):.1f} s "
                 f"of {t0:.0f}–{t0 + dur:.0f} s (◀ ▶ 10 s, ◀◀ ▶▶ 1 min; toolbar to zoom)")
        rp = self.detection.rpeaks_ok
        self._slots["breathing"].update(
            lambda fig: draw_breathing(fig, res, np.asarray(x), fs, t0, view, rp))

    def _breathing_step(self: ECGApp, d: float) -> None:
        self._br_view = getattr(self, "_br_view", 0.0) + d * VIEW_S
        self._draw_breathing()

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

    def _run_breathing(self: ECGApp, tune: bool = False) -> None:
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
        n_beats = len(rp)
        filepath = self.signal.filepath

        def work() -> None:
            try:
                b_, bl_, k_ = band, blank, k
                if tune:
                    tu = resp.auto_tune(x, fs, rp)
                    box["tune"] = tu
                    b_, bl_, k_ = tu.band, tu.blank_ms, tu.k
                box["res"] = resp.detect_breaths(x, fs, rp, band=b_, k_prominence=k_,
                                                 blank_ms=bl_)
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
                self.analysis.breathing_tuning = box["tune"]
                self._set_breathing_entries(box["tune"])
            else:
                self.analysis.breathing_tuning = None
            self.analysis.breathing = box["res"]
            self.analysis.breathing_basis = n_beats
            self._refresh_breathing_tab()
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
        res = self._breathing_current()
        rows = res.rows() if res is not None else []
        t = self.signal.time
        t0 = float(t[0]) if t is not None and len(t) else 0.0
        pause, sigh = resp.pauses_and_sighs(res) if res is not None else ((), ())
        for i, r in enumerate(rows):
            for key in ("t_on_s", "t_peak_s", "t_off_s"):
                r[key] = round(r[key] + t0, 4)
            r["pause_before"] = bool(pause[i - 1]) if i > 0 and len(pause) >= i else False
            r["sigh"] = bool(sigh[i]) if len(sigh) > i else False
        with open(path, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]) if rows else ["breath"])
            w.writeheader()
            w.writerows(rows)
        self.lbl_br_status.configure(text=f"{len(rows)} breaths written to {path}",
                                     text_color=TEXT)
        return len(rows)
